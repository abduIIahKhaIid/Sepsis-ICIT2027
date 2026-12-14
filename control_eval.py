"""Second review round: a time-in-ICU control arm and a seed check. Results of run_all.py are not changed.

1. Control arm VT = V + hours since ICU admission (ICULOS, excluded from every main arm).
   Question: does the internal gain and the transfer loss of the count features (VMc) come from time in the
   unit? VT is fitted exactly like the main arms (same folds, tuning, seeds) and evaluated with the same
   patient bootstrap draws as run_all.py (same seeds), so contrasts with the cached V, VMc and VM
   predictions are paired. Writes
     results/control_results.csv       metrics of V, VMc, VM (cached) and VT (new), internal and transfer
     results/control_differences.csv  VT-V, VMc-VT, VM-VT within settings; transfer gap of VT;
                                      gap differences gap(VT)-gap(V), gap(VMc)-gap(VT), gap(VM)-gap(VT);
                                      p_boot as in run_all.py, Holm-adjusted per metric within this file
     results/control_check.csv        V, VMc, VM point estimates here minus main_results.csv (should be 0)
2. Seed check: arms V, VL, VM, VMf refitted with two further seeds (folds, inner hold-out, XGBoost row and
   column subsampling), XGBoost settings fixed to those selected in v6. Hour-level AUROC only, point
   estimates. Writes results/seed_check.csv (one row per model, arm, source, seed; seed 0 = cached v6).

Usage: python control_eval.py --cache-dir CACHE --pred-file CACHE/predictions.npz [--n-boot 1000] [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_all as R  # noqa: E402
from src import data as D  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import features as F  # noqa: E402
from src import models as M  # noqa: E402

MODELS = ["logreg", "xgboost"]
CACHED_ARMS = ["V", "VMc", "VM"]
EVAL_ARMS = CACHED_ARMS + ["VT"]
CONTRASTS = [("VT", "V"), ("VMc", "VT"), ("VM", "VT")]
SEED_ARMS = ["V", "VL", "VM", "VMf"]
SEED_OFFSETS = [10000, 20000]


def run_job(model, H, S, h, preds, thr, cfg, n_boot, seed):
    ts = E.TargetSet(h["y"], h["row_patient"], h["iculos"], h["septic_pat"], h["onset_pat"],
                     cfg["evaluation"]["ece_bins"])
    vecs, labels = [], []
    for arm in EVAL_ARMS:
        vecs.append(E.ScoreVector(ts, preds[(model, arm, H, H)], thr[(model, arm, H)]))
        labels.append({"model": model, "arm": arm, "setting": f"internal_{H}"})
        vecs.append(E.ScoreVector(ts, preds[(model, arm, S, H)], thr[(model, arm, S)]))
        labels.append({"model": model, "arm": arm, "setting": f"{S}->{H}"})
    point, boot = E.run_bootstrap(ts, vecs, n_boot, seed, cfg["evaluation"]["calibration_newton_iters_boot"])
    return labels, point, boot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--pred-file", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--skip-seed-check", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    cfg["paths"]["cache_dir"] = a.cache_dir
    cfg["run_tag"] = ""
    seed = cfg["seed"]
    n_boot = a.n_boot or cfg["evaluation"]["n_bootstrap"]
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    device = M.detect_device(cfg["models"]["xgboost"]["device"])
    hospitals = list(cfg["hospitals"])
    vital_proc = bool(cfg["features"]["vital_process_features"])

    dfs = {h: D.add_label_info(D.load_hospital(cfg, h), cfg) for h in hospitals}
    _, shared_labs, _ = R.practice_audit(dfs, cfg)
    hosp = {h: R.prepare_hospital(dfs[h], cfg) for h in hospitals}
    del dfs
    groups, colnames = hosp[hospitals[0]]["groups"], hosp[hospitals[0]]["colnames"]
    col_idx = {c: i for i, c in enumerate(colnames)}
    arm_idx = {arm: np.array([col_idx[c] for c in F.arm_columns(groups, arm, vital_proc, shared_labs)])
               for arm in F.ARMS}
    print(f"[control] device={device}; V has {len(arm_idx['V'])} features, VT {len(arm_idx['V']) + 1}")

    z = np.load(a.pred_file, allow_pickle=True)
    cached = {tuple(k.split("|")): z[k] for k in z.files}
    preds = {k: v for k, v in cached.items() if k[1] in CACHED_ARMS}

    def x_of(h, arm):
        if arm == "VT":
            return np.hstack([hosp[h]["X"][:, arm_idx["V"]], hosp[h]["iculos"][:, None].astype("float32")])
        return hosp[h]["X"][:, arm_idx[arm]]

    tuning = []
    timing = {}
    t1 = time.time()
    for S in hospitals:
        T = [x for x in hospitals if x != S][0]
        hs, ht = hosp[S], hosp[T]
        fold = M.patient_folds(hs["septic_pat"], cfg["cv"]["n_folds"], seed)
        XS, XT = x_of(S, "VT"), x_of(T, "VT")
        for model in MODELS:
            params = {}
            if model == "xgboost":
                params, table = M.tune_xgb(XS, hs["y"], hs["row_patient"], hs["septic_pat"], cfg, seed, device)
                tuning += [{"source_hospital": S, "arm": "VT", **r,
                            "selected": all(r[k] == v for k, v in params.items())} for r in table]
            oof, _ = M.oof_predict(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], fold, cfg, params,
                                   seed, device)
            full = M.fit_full(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], cfg, params, seed, device)
            preds[(model, "VT", S, S)] = oof.astype("float64")
            preds[(model, "VT", S, T)] = full.predict(XT).astype("float64")
            print(f"[control] {model} VT source={S}: AUROC internal "
                  f"{roc_auc_score(hs['y'], preds[(model, 'VT', S, S)]):.4f}, transfer "
                  f"{roc_auc_score(ht['y'], preds[(model, 'VT', S, T)]):.4f} ({time.time() - t1:.0f}s)", flush=True)
    timing["control_models_s"] = time.time() - t1
    pd.DataFrame(tuning).to_csv(res / "control_xgb_tuning.csv", index=False)
    np.savez_compressed(Path(a.cache_dir) / "predictions_control.npz",
                        **{"|".join(k): v for k, v in preds.items() if k[1] == "VT"})

    # ---------------------------------------------------------------- seed check (point estimates)
    if not a.skip_seed_check:
        t1 = time.time()
        sel = pd.read_csv(res / "xgb_tuning.csv")
        sel = sel[sel.selected]
        rows = []
        for S in hospitals:
            T = [x for x in hospitals if x != S][0]
            hs, ht = hosp[S], hosp[T]
            for arm in SEED_ARMS:
                XS, XT = x_of(S, arm), x_of(T, arm)
                r0 = sel[(sel.source_hospital == S) & (sel.arm == arm)].iloc[0]
                xparams = {"max_depth": int(r0.max_depth), "min_child_weight": int(r0.min_child_weight)}
                for model in MODELS:
                    params = xparams if model == "xgboost" else {}
                    rows.append({"model": model, "arm": arm, "source": S, "seed_offset": 0,
                                 "auroc_internal": roc_auc_score(hs["y"], cached[(model, arm, S, S)]),
                                 "auroc_transfer": roc_auc_score(ht["y"], cached[(model, arm, S, T)])})
                    for off in SEED_OFFSETS:
                        sd = seed + off
                        fold = M.patient_folds(hs["septic_pat"], cfg["cv"]["n_folds"], sd)
                        oof, _ = M.oof_predict(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], fold,
                                               cfg, params, sd, device)
                        full = M.fit_full(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], cfg, params,
                                          sd, device)
                        rows.append({"model": model, "arm": arm, "source": S, "seed_offset": off,
                                     "auroc_internal": roc_auc_score(hs["y"], oof),
                                     "auroc_transfer": roc_auc_score(ht["y"], full.predict(XT))})
                        print(f"[seed] {model} {arm} {S} +{off}: {rows[-1]['auroc_internal']:.4f} "
                              f"{rows[-1]['auroc_transfer']:.4f} ({time.time() - t1:.0f}s)", flush=True)
                        pd.DataFrame(rows).to_csv(res / "seed_check.csv", index=False)
        timing["seed_check_s"] = time.time() - t1

    for h in hospitals:
        hosp[h].pop("X", None)

    # ---------------------------------------------------------------- thresholds as in run_all.py
    thr = {}
    target = cfg["threshold"]["target_patient_sensitivity"]
    for S in hospitals:
        hs = hosp[S]
        tsS = E.TargetSet(hs["y"], hs["row_patient"], hs["iculos"], hs["septic_pat"], hs["onset_pat"])
        for model in MODELS:
            for arm in EVAL_ARMS:
                thr[(model, arm, S)] = E.threshold_at_sensitivity(tsS, preds[(model, arm, S, S)], target)

    # ---------------------------------------------------------------- bootstrap with run_all.py's seeds
    t1 = time.time()
    args = []
    for k, (model, H) in enumerate([(m, h) for m in MODELS for h in hospitals]):
        S = [x for x in hospitals if x != H][0]
        args.append((model, H, S, seed + 1000 + k))
    out = Parallel(n_jobs=a.jobs, backend="multiprocessing")(
        delayed(run_job)(m, H, S, hosp[H], {k: v for k, v in preds.items() if k[0] == m and k[3] == H},
                         thr, cfg, n_boot, sd) for m, H, S, sd in args)
    timing["bootstrap_s"] = time.time() - t1

    main_rows, diff_rows = [], []
    for labels, point, boot in out:
        lo, hi = E.ci(boot)
        for j, lab in enumerate(labels):
            for m_i, metric in enumerate(E.METRICS):
                main_rows.append({**lab, "metric": metric, "estimate": point[j, m_i],
                                  "ci_low": lo[j, m_i], "ci_high": hi[j, m_i]})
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
        gp, gb = {}, {}
        for arm in EVAL_ARMS:
            i, j = idx[(arm, transfer)], idx[(arm, internal)]
            gp[arm], gb[arm] = point[i] - point[j], boot[:, i] - boot[:, j]
            add("transfer_gap", f"{transfer} minus {internal}", arm, gp[arm], gb[arm])
        for a1, a0 in CONTRASTS:
            add("gap_difference", f"{transfer} minus {internal}", f"gap({a1})-gap({a0})",
                gp[a1] - gp[a0], gb[a1] - gb[a0])

    main = pd.DataFrame(main_rows)
    main.to_csv(res / "control_results.csv", index=False)
    diffs = pd.DataFrame(diff_rows)
    diffs["p_holm"] = np.nan
    for metric, g in diffs.groupby("metric"):
        diffs.loc[g.index, "p_holm"] = E.holm(g["p_boot"].to_numpy())
    diffs.to_csv(res / "control_differences.csv", index=False)

    ref = pd.read_csv(res / "main_results.csv")
    chk = main[main.arm.isin(CACHED_ARMS)].merge(ref, on=["model", "arm", "setting", "metric"],
                                                 suffixes=("", "_v6"))
    chk["diff_estimate"] = chk["estimate"] - chk["estimate_v6"]
    chk["diff_ci_low"] = chk["ci_low"] - chk["ci_low_v6"]
    chk[["model", "arm", "setting", "metric", "estimate", "estimate_v6", "diff_estimate", "diff_ci_low"]].to_csv(
        res / "control_check.csv", index=False)
    timing["total_s"] = time.time() - t0
    (res / "control_run_info.json").write_text(json.dumps(
        {"seed": seed, "n_bootstrap": n_boot, "xgb_device": device, "control_arm": "VT = V + ICULOS",
         "seed_offsets": SEED_OFFSETS, "seed_arms": SEED_ARMS, "timing_seconds": timing,
         "check_max_abs_diff_estimate": float(np.nanmax(np.abs(chk["diff_estimate"]))),
         "check_max_abs_diff_ci_low": float(np.nanmax(np.abs(chk["diff_ci_low"])))}, indent=2))
    print(f"[control] done in {timing['total_s'] / 60:.1f} min; check max diff "
          f"{np.nanmax(np.abs(chk['diff_estimate'])):.2e}")


if __name__ == "__main__":
    main()
