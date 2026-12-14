"""End-to-end pipeline: data audit -> features -> models (internal CV and transfer) -> evaluation -> figures.

Usage
  python run_all.py                       # full run, writes results/ and figures/
  python run_all.py --subset 1000 --n-boot 50   # quick test, writes results_subset1000/ and figures_subset1000/
  python run_all.py --eval-only           # re-use cached predictions, redo evaluation + figures
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import data as D  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import features as F  # noqa: E402
from src import models as M  # noqa: E402
from src import plots as PL  # noqa: E402
from src.tracking import Tracker  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

MODELS = ["logreg", "xgboost"]
CONTRASTS = [("VM", "V"), ("VL", "V"), ("VLM", "VL"),
             # v5: which part of the measurement process carries the signal, and the practice-shift filter
             ("VMn", "V"), ("VMh", "V"), ("VMc", "V"), ("VMf", "V"), ("VMf", "VM"),
             ("VLMf", "VL"), ("VLMf", "VLM")]


def rss_gb() -> float:
    """Current resident memory of this process in GB (Linux; 0 elsewhere)."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def peak_gb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except Exception:
        return 0.0


def _log_quick(tracker, model, arm, S, T, hs, ht, preds):
    """Hour-level AUROC of the out-of-fold and transferred predictions, for live monitoring."""
    try:
        tracker.metric(f"quick_auroc/{model}/{arm}/internal_{S}", roc_auc_score(hs["y"], preds[(model, arm, S, S)]))
        tracker.metric(f"quick_auroc/{model}/{arm}/{S}->{T}", roc_auc_score(ht["y"], preds[(model, arm, S, T)]))
    except Exception as e:  # noqa: BLE001
        print(f"[comet] quick AUROC skipped: {e}")


def check_config_hash(cfg: dict, ckpt_dir: Path):
    """Refuse to reuse checkpoints that were made with different modelling settings."""
    keys = ["seed", "variables", "label", "features", "cv", "models", "hospitals"]
    h = hashlib.sha256(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()).hexdigest()
    f = ckpt_dir / "config_hash.txt"
    if f.exists() and f.read_text().strip() != h:
        raise SystemExit(f"Checkpoints in {ckpt_dir} were made with a different config.yaml. "
                         "Use a new --cache-dir or delete that folder.")
    f.write_text(h)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--subset", type=int, default=None, help="patients per hospital (quick test)")
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--jobs", type=int, default=None, help="parallel bootstrap jobs")
    p.add_argument("--tag", default=None, help="suffix for results/figures/cache names (e.g. SYNTHETIC)")
    p.add_argument("--comet-project", default=None, help="Comet project (default: config tracking.comet_project)")
    p.add_argument("--comet-name", default=None, help="Comet experiment name")
    p.add_argument("--no-comet", action="store_true")
    p.add_argument("--cache-dir", default=None,
                   help="where data cache and checkpoints live (put it on Google Drive to survive disconnects)")
    return p.parse_args()


def practice_audit(dfs: dict[str, pd.DataFrame], cfg: dict):
    """Label-free practice-shift filter: per lab, the fraction of patients never measured in each hospital.

    A lab keeps its measurement-process features in arms VMf/VLMf only if the two fractions differ by at
    most features.practice_shift_max_never_diff. Only measurement presence is used, never the outcome.
    """
    hospitals = list(dfs)
    rows = []
    for lab in cfg["variables"]["labs"]:
        r = {"lab": lab}
        for h, df in dfs.items():
            ever = df[lab].notna().groupby(df["pid"], sort=False).any()
            r[f"never_measured_{h}"] = float((~ever).mean())
        r["abs_diff"] = abs(r[f"never_measured_{hospitals[0]}"] - r[f"never_measured_{hospitals[1]}"])
        rows.append(r)
    tab = pd.DataFrame(rows)
    thr = float(cfg["features"]["practice_shift_max_never_diff"])
    tab["kept_in_filtered_arms"] = tab["abs_diff"] <= thr
    return tab, sorted(tab.loc[tab.kept_in_filtered_arms, "lab"]), thr


def prepare_hospital(df: pd.DataFrame, cfg: dict):
    """Features for all rows, then keep evaluated rows. Returns a dict of arrays."""
    X_all, groups = F.build_features(df, cfg)
    ev = df["eval_row"].to_numpy()
    sub = df.loc[ev, ["pid", "ICULOS", "SepsisLabel", "septic", "onset_h"]].reset_index(drop=True)
    codes, uniq = pd.factorize(sub["pid"], sort=False)
    pat = sub.groupby(codes, sort=False).agg(septic=("septic", "first"), onset=("onset_h", "first"))
    return {
        "X": X_all.loc[ev].to_numpy("float32"),
        "colnames": list(X_all.columns),
        "groups": groups,
        "y": sub["SepsisLabel"].to_numpy("int8"),
        "row_patient": codes,
        "iculos": sub["ICULOS"].to_numpy("float64"),
        "septic_pat": pat["septic"].to_numpy(bool),
        "onset_pat": pat["onset"].to_numpy("float64"),
        "pids": np.asarray(uniq),
    }


def evaluate_job(model, H, S, hosp, preds, thr, cfg, n_boot, seed):
    h = hosp[H]
    ts = E.TargetSet(h["y"], h["row_patient"], h["iculos"], h["septic_pat"], h["onset_pat"],
                     cfg["evaluation"]["ece_bins"])
    vecs, labels = [], []
    for arm in F.ARMS:
        vecs.append(E.ScoreVector(ts, preds[(model, arm, H, H)], thr[(model, arm, H)]["thr"]))
        labels.append({"model": model, "arm": arm, "setting": f"internal_{H}",
                       "train_hospital": H, "test_hospital": H,
                       "threshold": thr[(model, arm, H)]["thr"], "threshold_set_on": f"{H} out-of-fold",
                       "source_alert_rate_hours": thr[(model, arm, H)]["rate"],
                       "matched_threshold": np.nan})
        tm = thr[(model, arm, S)].get(f"matched_on_{H}") if cfg["threshold"]["run_alert_rate_matching"] else None
        vecs.append(E.ScoreVector(ts, preds[(model, arm, S, H)], thr[(model, arm, S)]["thr"], tm))
        labels.append({"model": model, "arm": arm, "setting": f"{S}->{H}",
                       "train_hospital": S, "test_hospital": H,
                       "threshold": thr[(model, arm, S)]["thr"], "threshold_set_on": f"{S} out-of-fold",
                       "source_alert_rate_hours": thr[(model, arm, S)]["rate"],
                       "matched_threshold": np.nan if tm is None else tm})
    point, boot = E.run_bootstrap(ts, vecs, n_boot, seed,
                                  cfg["evaluation"]["calibration_newton_iters_boot"])
    cal = []
    for v, lab in zip(vecs, labels):
        for kind in ("equal_width", "quantile"):
            lo_, up_, n, mp, obs = v.calibration_bins(kind)
            for b in range(len(n)):
                cal.append({**{k: lab[k] for k in ("model", "arm", "setting")}, "bin_type": kind,
                            "bin": b, "bin_lower": lo_[b], "bin_upper": up_[b], "n_hours": int(n[b]),
                            "mean_predicted": mp[b], "observed_rate": obs[b]})
    meta = {"n_patients": ts.P, "n_septic": int(ts.septic.sum()), "n_hours": len(ts.y)}
    return labels, point, boot, cal, meta


def main():
    a = parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.raw_dir:
        cfg["paths"]["raw_dir"] = a.raw_dir
    if a.cache_dir:
        cfg["paths"]["cache_dir"] = a.cache_dir
    n_boot = a.n_boot or cfg["evaluation"]["n_bootstrap"]
    jobs = a.jobs or cfg["evaluation"]["n_jobs"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    tag = "" if a.subset is None else f"_subset{a.subset}"
    if a.tag:
        tag += f"_{a.tag}"
    cfg["run_tag"] = tag
    res_dir = Path(cfg["paths"]["results_dir"] + tag)
    fig_dir = Path(cfg["paths"]["figures_dir"] + tag)
    cache_dir = Path(cfg["paths"]["cache_dir"])
    for d in (res_dir, fig_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    timing = {}
    t0 = time.time()
    hospitals = list(cfg["hospitals"])
    vital_proc = bool(cfg["features"]["vital_process_features"])
    device = M.detect_device(cfg["models"]["xgboost"]["device"])
    print(f"[run] hospitals={hospitals} subset={a.subset} n_boot={n_boot} xgb_device={device}")
    project = None if a.no_comet else (a.comet_project or cfg.get("tracking", {}).get("comet_project"))
    tags = ["full" if a.subset is None else f"subset{a.subset}"] + ([a.tag] if a.tag else [])
    tracker = Tracker(project, a.comet_name or ("full-run" if a.subset is None else f"subset-{a.subset}"), tags)
    tracker.params({**cfg, "run": {"subset": a.subset, "n_boot": n_boot, "xgb_device": device,
                                   "eval_only": a.eval_only}})
    try:
        _main_body(a, cfg, n_boot, jobs, seed, tag, res_dir, fig_dir, cache_dir, timing, t0,
                   hospitals, vital_proc, device, tracker)
        tracker.other("status", "finished")
    except BaseException as e:
        tracker.other("status", f"failed: {type(e).__name__}: {e}")
        raise
    finally:
        tracker.end()


def _main_body(a, cfg, n_boot, jobs, seed, tag, res_dir, fig_dir, cache_dir, timing, t0,
               hospitals, vital_proc, device, tracker):

    # ---------------------------------------------------------------- data, audit, features
    dfs = {h: D.add_label_info(D.load_hospital(cfg, h, a.subset), cfg) for h in hospitals}
    aud = D.audit(dfs, cfg)
    aud.to_csv(res_dir / "data_audit.csv", index=False)
    tracker.table(res_dir / "data_audit.csv")
    coh = aud[aud.section == "cohort"]
    tracker.metrics({f"audit/{r.hospital}/{r.variable}/{r.statistic}": r.value for r in coh.itertuples()})
    pa, shared_labs, pa_thr = practice_audit(dfs, cfg)
    pa.to_csv(res_dir / "practice_audit.csv", index=False)
    tracker.table(res_dir / "practice_audit.csv")
    print(f"[practice] {len(shared_labs)} of {len(pa)} labs keep M features (|never-measured diff| <= {pa_thr}); "
          f"removed: {sorted(set(pa.lab) - set(shared_labs))}")
    timing["load_audit_s"] = time.time() - t0
    hosp = {}
    for h in hospitals:
        t1 = time.time()
        hosp[h] = prepare_hospital(dfs[h], cfg)
        print(f"[features] {h}: X={hosp[h]['X'].shape} in {time.time() - t1:.0f}s")
    del dfs
    timing["features_s"] = time.time() - t0 - timing["load_audit_s"]
    groups, colnames = hosp[hospitals[0]]["groups"], hosp[hospitals[0]]["colnames"]
    col_idx = {c: i for i, c in enumerate(colnames)}
    arm_idx = {arm: np.array([col_idx[c] for c in F.arm_columns(groups, arm, vital_proc, shared_labs)])
               for arm in F.ARMS}
    for arm in F.ARMS:
        print(f"[arms] {arm}: {len(arm_idx[arm])} features")
    # strict nesting checks
    s = {arm: set(arm_idx[arm]) for arm in F.ARMS}
    assert s["V"] < s["VM"] and s["V"] < s["VL"] and s["VLM"] == s["VM"] | s["VL"]
    assert s["VLM"] - s["VL"] == s["VM"] - s["V"]
    for arm in ("VMn", "VMh", "VMc"):
        assert s["V"] < s[arm] < s["VM"], arm
    assert s["VMn"] | s["VMh"] | s["VMc"] == s["VM"]
    # the filtered arms may equal V/VL (no lab kept) or VM/VLM (all labs kept)
    assert s["V"] <= s["VMf"] <= s["VM"] and s["VL"] <= s["VLMf"] <= s["VLM"]
    assert s["VLMf"] - s["VL"] == s["VMf"] - s["V"]

    pred_file = cache_dir / f"predictions{tag}.npz"
    ckpt_dir = cache_dir / f"checkpoints{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    check_config_hash(cfg, ckpt_dir)
    t2 = time.time()
    if a.eval_only:
        z = np.load(pred_file, allow_pickle=True)
        preds = {tuple(k.split("|")): z[k] for k in z.files}
    else:
        preds, tuning_rows, imp_rows = {}, [], []
        for S in hospitals:
            T = [x for x in hospitals if x != S][0]
            hs, ht = hosp[S], hosp[T]
            fold = M.patient_folds(hs["septic_pat"], cfg["cv"]["n_folds"], seed)
            for arm in F.ARMS:
                XS = XT = None
                names = [colnames[i] for i in arm_idx[arm]]
                for model in MODELS:
                    ck = ckpt_dir / f"{model}_{arm}_{S}.npz"
                    if ck.exists():
                        z = np.load(ck)
                        preds[(model, arm, S, S)], preds[(model, arm, S, T)] = z["oof"], z["transfer"]
                        side = json.loads((ckpt_dir / f"{model}_{arm}_{S}.json").read_text())
                        tuning_rows += side["tuning"]
                        imp_rows += side["importance"]
                        print(f"[model] {model:8s} arm={arm:3s} source={S}: loaded checkpoint")
                        _log_quick(tracker, model, arm, S, T, hs, ht, preds)
                        continue
                    if XS is None:
                        XS, XT = hs["X"][:, arm_idx[arm]], ht["X"][:, arm_idx[arm]]
                    t3 = time.time()
                    params, tun, imp = {}, [], []
                    if model == "xgboost":
                        params, table = M.tune_xgb(XS, hs["y"], hs["row_patient"], hs["septic_pat"],
                                                   cfg, seed, device)
                        tun = [{"source_hospital": S, "arm": arm, **r,
                                "selected": all(r[k] == v for k, v in params.items())} for r in table]
                    oof, iters = M.oof_predict(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"],
                                               fold, cfg, params, seed, device)
                    full = M.fit_full(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"],
                                      cfg, params, seed, device)
                    p_oof, p_tr = oof.astype("float64"), full.predict(XT).astype("float64")
                    if model == "xgboost" and arm == "VLM":
                        gain = full.total_gain(names)
                        tot = sum(gain.values())
                        imp = [{"source_hospital": S, "group": g,
                                "share_total_gain": sum(gain.get(c, 0.0) for c in groups[g]) / tot}
                               for g in F.arm_groups("VLM", vital_proc)]
                    # write the checkpoint atomically (a crash cannot leave a half-written file)
                    tmp = ckpt_dir / f"{model}_{arm}_{S}.tmp.npz"
                    np.savez(tmp, oof=p_oof, transfer=p_tr)
                    (ckpt_dir / f"{model}_{arm}_{S}.json").write_text(
                        json.dumps({"tuning": tun, "importance": imp}, default=float))
                    tmp.replace(ck)
                    preds[(model, arm, S, S)], preds[(model, arm, S, T)] = p_oof, p_tr
                    tuning_rows += tun
                    imp_rows += imp
                    del full, oof
                    gc.collect()
                    secs = time.time() - t3
                    print(f"[model] {model:8s} arm={arm:3s} source={S}: {secs:.0f}s "
                          f"(RAM now {rss_gb():.1f} GB, peak {peak_gb():.1f} GB)", flush=True)
                    tracker.metric(f"train_seconds/{model}/{arm}/{S}", secs)
                    tracker.metric("ram_peak_gb", peak_gb())
                    _log_quick(tracker, model, arm, S, T, hs, ht, preds)
                del XS, XT
                gc.collect()
        np.savez_compressed(pred_file, **{"|".join(k): v for k, v in preds.items()})
        pd.DataFrame(tuning_rows).to_csv(res_dir / "xgb_tuning.csv", index=False)
        pd.DataFrame(imp_rows).to_csv(res_dir / "feature_group_importance.csv", index=False)
    timing["models_s"] = time.time() - t2

    # the feature matrices are not needed any more; keep the bootstrap workers small
    for h in hospitals:
        hosp[h].pop("X", None)

    # ---------------------------------------------------------------- thresholds
    thr = {}
    target_sens = cfg["threshold"]["target_patient_sensitivity"]
    for S in hospitals:
        T = [x for x in hospitals if x != S][0]
        hs = hosp[S]
        tsS = E.TargetSet(hs["y"], hs["row_patient"], hs["iculos"], hs["septic_pat"], hs["onset_pat"])
        for model in MODELS:
            for arm in F.ARMS:
                oof = preds[(model, arm, S, S)]
                t_ = E.threshold_at_sensitivity(tsS, oof, target_sens)
                rate = E.alert_rate(oof, t_)
                thr[(model, arm, S)] = {"thr": t_, "rate": rate,
                                        f"matched_on_{T}": E.matched_threshold(preds[(model, arm, S, T)], rate)}

    # ---------------------------------------------------------------- evaluation (bootstrap)
    t4 = time.time()
    jobs_args = []
    for k, (model, H) in enumerate([(m, h) for m in MODELS for h in hospitals]):
        S = [x for x in hospitals if x != H][0]
        jobs_args.append((model, H, S, seed + 1000 + k))
    def _slim_preds(model, H, S):
        return {k: v for k, v in preds.items() if k[0] == model and k[3] == H}

    out = Parallel(n_jobs=jobs, verbose=0)(
        delayed(evaluate_job)(m, H, S, {H: hosp[H]}, _slim_preds(m, H, S), thr, cfg, n_boot, sd)
        for m, H, S, sd in jobs_args)
    timing["bootstrap_s"] = time.time() - t4

    main_rows, diff_rows, ab_rows, cal_rows = [], [], [], []
    for labels, point, boot, cal, meta in out:
        cal_rows += cal
        lo, hi = E.ci(boot)
        for j, lab in enumerate(labels):
            for m_i, metric in enumerate(E.METRICS):
                main_rows.append({**{k: lab[k] for k in ("model", "arm", "setting", "train_hospital",
                                                          "test_hospital")},
                                  "metric": metric, "estimate": point[j, m_i],
                                  "ci_low": lo[j, m_i], "ci_high": hi[j, m_i], **meta})
            row = {k: lab[k] for k in ("model", "arm", "setting", "train_hospital", "test_hospital",
                                       "threshold", "threshold_set_on", "source_alert_rate_hours")}
            for metric in ["sensitivity", "specificity", "ppv", "alerts_per_100pd", "median_lead_h",
                           "alert_rate_hours"]:
                m_i = E.METRICS.index(metric)
                row.update({metric: point[j, m_i], f"{metric}_ci_low": lo[j, m_i],
                            f"{metric}_ci_high": hi[j, m_i]})
            m_i = E.METRICS.index("sensitivity_matched")
            row.update({"matched_threshold": lab["matched_threshold"],
                        "sensitivity_matched": point[j, m_i],
                        "sensitivity_matched_ci_low": lo[j, m_i],
                        "sensitivity_matched_ci_high": hi[j, m_i], **meta})
            ab_rows.append(row)
        idx = {(lab["arm"], lab["setting"]): j for j, lab in enumerate(labels)}
        model = labels[0]["model"]
        settings = list(dict.fromkeys(lab["setting"] for lab in labels))
        internal = [s_ for s_ in settings if s_.startswith("internal")][0]
        transfer = [s_ for s_ in settings if "->" in s_][0]

        def add(ctype, setting, contrast, d_point, d_boot):
            dlo, dhi = E.ci(d_boot)
            p_boot, p_pct = E.boot_pvalues(d_point, d_boot)
            for m_i, metric in enumerate(E.METRICS):
                diff_rows.append({"model": model, "contrast_type": ctype, "setting": setting,
                                  "contrast": contrast, "metric": metric, "estimate": d_point[m_i],
                                  "ci_low": dlo[m_i], "ci_high": dhi[m_i],
                                  "p_boot": p_boot[m_i], "p_percentile": p_pct[m_i]})

        for setting in settings:
            for a1, a0 in CONTRASTS:
                i, j = idx[(a1, setting)], idx[(a0, setting)]
                add("arm_within_setting", setting, f"{a1}-{a0}", point[i] - point[j], boot[:, i] - boot[:, j])
        gap_p, gap_b = {}, {}
        for arm in F.ARMS:
            i, j = idx[(arm, transfer)], idx[(arm, internal)]
            gap_p[arm], gap_b[arm] = point[i] - point[j], boot[:, i] - boot[:, j]
            add("transfer_gap", f"{transfer} minus {internal}", arm, gap_p[arm], gap_b[arm])
        for a1, a0 in CONTRASTS:
            add("gap_difference", f"{transfer} minus {internal}", f"gap({a1})-gap({a0})",
                gap_p[a1] - gap_p[a0], gap_b[a1] - gap_b[a0])

    main = pd.DataFrame(main_rows)
    cal = pd.DataFrame(cal_rows)
    main.to_csv(res_dir / "main_results.csv", index=False)
    diffs = pd.DataFrame(diff_rows)
    # Holm correction, one family per metric: every contrast of every type, model and setting.
    # Fixed before any p-value was seen (v5 tests run).
    diffs["p_holm"] = np.nan
    for metric, g in diffs.groupby("metric"):
        diffs.loc[g.index, "p_holm"] = E.holm(g["p_boot"].to_numpy())
    diffs["significant_holm_0.05"] = diffs["p_holm"] < 0.05
    diffs.to_csv(res_dir / "arm_differences.csv", index=False)
    pd.DataFrame(ab_rows).to_csv(res_dir / "alert_burden.csv", index=False)
    cal.to_csv(res_dir / "calibration.csv", index=False)

    # ---------------------------------------------------------------- figures
    PL.fig_discrimination(main, hospitals, fig_dir / "fig1_discrimination_by_arm.pdf")
    PL.fig_reliability(cal, hospitals, fig_dir / "fig2_reliability_transfer.pdf")
    PL.fig_transfer_gap(diffs, fig_dir / "fig4_transfer_gap_by_arm.pdf")
    imp_file = res_dir / "feature_group_importance.csv"
    if imp_file.exists() and imp_file.stat().st_size > 1:
        PL.fig_importance(pd.read_csv(imp_file), hospitals, fig_dir / "fig3_feature_group_importance.pdf")

    timing["total_s"] = time.time() - t0
    for f in ["main_results.csv", "arm_differences.csv", "alert_burden.csv", "calibration.csv",
              "xgb_tuning.csv", "feature_group_importance.csv", "practice_audit.csv"]:
        if (res_dir / f).exists():
            tracker.table(res_dir / f)
    tracker.metrics({f"{r.metric}/{r.model}/{r.arm}/{r.setting}": r.estimate
                     for r in main.itertuples() if np.isfinite(r.estimate)})
    for f in sorted(fig_dir.glob("*.pdf")):
        tracker.asset(f)
    for f in sorted(fig_dir.glob("*.png")):
        tracker.image(f)
    tracker.metrics({f"timing/{k}": v for k, v in timing.items()})
    import sklearn
    import xgboost
    info = {"subset_patients_per_hospital": a.subset, "n_bootstrap": n_boot, "seed": seed,
            "xgb_device": device, "xgb_missing_values": cfg["models"]["xgboost"]["missing_values"],
            "vital_process_features": vital_proc, "timing_seconds": timing,
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "arms_n_features": {arm: int(len(arm_idx[arm])) for arm in F.ARMS},
            "practice_shift_max_never_diff": pa_thr, "shared_practice_labs": shared_labs,
            "removed_practice_labs": sorted(set(pa.lab) - set(shared_labs)),
            "logreg_class_weight": cfg["models"]["logreg"]["class_weight"],
            "thresholds": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in thr.items()}}
    (res_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=float))
    tracker.asset(res_dir / "run_info.json")
    print(f"[run] done in {timing['total_s'] / 60:.1f} min -> {res_dir}/, {fig_dir}/")


if __name__ == "__main__":
    main()
