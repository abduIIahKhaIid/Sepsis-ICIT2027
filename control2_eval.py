"""Third review round: nested time-in-ICU arms. Results of run_all.py and control_eval.py are not changed.

Adds hours since ICU admission (ICULOS) to three main arms: VTc = VMc + time, VTM = VM + time, VTL = VL + time.
With VT (= V + time, from control_eval.py) these give nested contrasts:
  VTc - VT   what counts add once time is in the model
  VTM - VT   what the full M block adds once time is in the model
  VTL - VT   what laboratory values add once time is in the model
  VTc - VMc, VTM - VM, VTL - VL   what time adds to each main arm
New arms are fitted exactly like the main arms (same folds, tuning, seeds) and evaluated with the same patient
bootstrap draws as run_all.py, so every contrast is paired. Writes
  results/control2_results.csv, control2_differences.csv (Holm per metric within this file),
  control2_check.csv (cached V, VMc, VM, VL and VT reproduce main_results.csv / control_results.csv),
  control2_xgb_tuning.csv, control2_run_info.json.

Usage: python control2_eval.py --cache-dir CACHE --pred-file CACHE/predictions.npz
       --vt-file predictions_control.npz [--results results] [--jobs 4]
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
CACHED_ARMS = ["V", "VMc", "VM", "VL"]
NEW_ARMS = {"VTc": "VMc", "VTM": "VM", "VTL": "VL"}          # new arm -> main arm it extends with time
EVAL_ARMS = CACHED_ARMS + ["VT"] + list(NEW_ARMS)
CONTRASTS = [("VTc", "VT"), ("VTM", "VT"), ("VTL", "VT"), ("VTc", "VMc"), ("VTM", "VM"), ("VTL", "VL")]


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
    p.add_argument("--vt-file", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--jobs", type=int, default=4)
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

    z = np.load(a.pred_file, allow_pickle=True)
    preds = {tuple(k.split("|")): z[k].astype("float64") for k in z.files if k.split("|")[1] in CACHED_ARMS}
    zt = np.load(a.vt_file, allow_pickle=True)
    preds.update({tuple(k.split("|")): zt[k].astype("float64") for k in zt.files})
    assert all((m, "VT", s, t) in preds for m in MODELS for s in hospitals for t in hospitals), "VT predictions"

    def x_of(h, arm):
        base = hosp[h]["X"][:, arm_idx[NEW_ARMS[arm]]]
        return np.hstack([base, hosp[h]["iculos"][:, None].astype(base.dtype)])

    tuning, timing = [], {}
    t1 = time.time()
    for S in hospitals:
        T = [x for x in hospitals if x != S][0]
        hs, ht = hosp[S], hosp[T]
        fold = M.patient_folds(hs["septic_pat"], cfg["cv"]["n_folds"], seed)
        for arm in NEW_ARMS:
            XS, XT = x_of(S, arm), x_of(T, arm)
            for model in MODELS:
                params = {}
                if model == "xgboost":
                    params, table = M.tune_xgb(XS, hs["y"], hs["row_patient"], hs["septic_pat"], cfg, seed, device)
                    tuning += [{"source_hospital": S, "arm": arm, **r,
                                "selected": all(r[k] == v for k, v in params.items())} for r in table]
                oof, _ = M.oof_predict(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], fold, cfg,
                                       params, seed, device)
                full = M.fit_full(model, XS, hs["y"], hs["row_patient"], hs["septic_pat"], cfg, params, seed,
                                  device)
                preds[(model, arm, S, S)] = oof.astype("float64")
                preds[(model, arm, S, T)] = full.predict(XT).astype("float64")
                print(f"[control2] {model} {arm} source={S}: AUROC internal "
                      f"{roc_auc_score(hs['y'], preds[(model, arm, S, S)]):.4f}, transfer "
                      f"{roc_auc_score(ht['y'], preds[(model, arm, S, T)]):.4f} ({time.time() - t1:.0f}s)",
                      flush=True)
    timing["models_s"] = time.time() - t1
    pd.DataFrame(tuning).to_csv(res / "control2_xgb_tuning.csv", index=False)
    np.savez_compressed(res / "predictions_control2.npz",
                        **{"|".join(k): v for k, v in preds.items() if k[1] in NEW_ARMS})
    for h in hospitals:
        hosp[h].pop("X", None)

    thr = {}
    target = cfg["threshold"]["target_patient_sensitivity"]
    for S in hospitals:
        hs = hosp[S]
        tsS = E.TargetSet(hs["y"], hs["row_patient"], hs["iculos"], hs["septic_pat"], hs["onset_pat"])
        for model in MODELS:
            for arm in EVAL_ARMS:
                thr[(model, arm, S)] = E.threshold_at_sensitivity(tsS, preds[(model, arm, S, S)], target)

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
            if arm in NEW_ARMS:
                add("transfer_gap", f"{transfer} minus {internal}", arm, gp[arm], gb[arm])
        for a1, a0 in CONTRASTS:
            add("gap_difference", f"{transfer} minus {internal}", f"gap({a1})-gap({a0})",
                gp[a1] - gp[a0], gb[a1] - gb[a0])

    main = pd.DataFrame(main_rows)
    main.to_csv(res / "control2_results.csv", index=False)
    diffs = pd.DataFrame(diff_rows)
    diffs["p_holm"] = np.nan
    for metric, g in diffs.groupby("metric"):
        diffs.loc[g.index, "p_holm"] = E.holm(g["p_boot"].to_numpy())
    diffs.to_csv(res / "control2_differences.csv", index=False)

    ref = pd.concat([pd.read_csv(res / "main_results.csv"), pd.read_csv(res / "control_results.csv")])
    ref = ref.drop_duplicates(["model", "arm", "setting", "metric"])
    chk = main[main.arm.isin(CACHED_ARMS + ["VT"])].merge(ref[["model", "arm", "setting", "metric", "estimate",
                                                              "ci_low"]],
                                                         on=["model", "arm", "setting", "metric"],
                                                         suffixes=("", "_ref"))
    chk["diff_estimate"] = chk["estimate"] - chk["estimate_ref"]
    chk["diff_ci_low"] = chk["ci_low"] - chk["ci_low_ref"]
    chk.to_csv(res / "control2_check.csv", index=False)
    timing["total_s"] = time.time() - t0
    (res / "control2_run_info.json").write_text(json.dumps(
        {"seed": seed, "n_bootstrap": n_boot, "xgb_device": device, "new_arms": NEW_ARMS,
         "contrasts": CONTRASTS, "timing_seconds": timing,
         "check_rows": int(len(chk)),
         "check_max_abs_diff_estimate": float(np.nanmax(np.abs(chk["diff_estimate"]))),
         "check_max_abs_diff_ci_low": float(np.nanmax(np.abs(chk["diff_ci_low"])))}, indent=2))
    print(f"[control2] done in {timing['total_s'] / 60:.1f} min; check max diff "
          f"{np.nanmax(np.abs(chk['diff_estimate'])):.2e} over {len(chk)} rows")


if __name__ == "__main__":
    main()
