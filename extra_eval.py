"""Extra evaluation requested in review: window sensitivity, alerts with suppression, target recalibration.

Uses the predictions cached by run_all.py (cache/predictions.npz); no model is refitted, and the
results of run_all.py are not changed. Writes
  results/extra_window_suppression.csv   per model x arm x setting, at the threshold used in alert_burden.csv:
      window sensitivity (a septic patient counts as detected only if an alert falls 1-12 h before onset)
      alerts per 100 patient-days with suppression (after a counted alert, none for the next 6 h)
  results/extra_recalibration.csv        transfer settings only, on a held-out half of the target patients:
      'source'  : source threshold, no recalibration (the paper's main setting, on the same half)
      'local'   : intercept-only recalibration and an 80%-sensitivity threshold, both fitted on the other half
                  of the target patients (needs local labels)
  results/extra_check.csv                reproduces sensitivity and alerts/100 pd of alert_burden.csv
Every interval is a 95% percentile interval from a patient-level bootstrap of the evaluated patients.

Usage: python extra_eval.py --cache-dir CACHE [--tag TAG] [--results results] [--n-boot 1000] [--jobs 4]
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
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import data as D  # noqa: E402
from src import evaluate as E  # noqa: E402

MODELS = ["logreg", "xgboost"]
WINDOW_H = 12          # detection window before onset, hours
SUPPRESS_H = 6         # alert suppression after a counted alert, hours
RECAL_ARMS = ["V", "VL", "VM", "VLM", "VMc", "VMf"]


def target_set(df: pd.DataFrame, cfg: dict) -> E.TargetSet:
    """The evaluated rows of one hospital, in the order used by run_all.prepare_hospital."""
    ev = df["eval_row"].to_numpy()
    sub = df.loc[ev, ["pid", "ICULOS", "SepsisLabel", "septic", "onset_h"]].reset_index(drop=True)
    codes, _ = pd.factorize(sub["pid"], sort=False)
    pat = sub.groupby(codes, sort=False).agg(septic=("septic", "first"), onset=("onset_h", "first"))
    return E.TargetSet(sub["SepsisLabel"].to_numpy("int8"), codes, sub["ICULOS"].to_numpy("float64"),
                       pat["septic"].to_numpy(bool), pat["onset"].to_numpy("float64"),
                       cfg["evaluation"]["ece_bins"])


def subset(ts: E.TargetSet, keep_pat: np.ndarray, *vectors):
    """TargetSet restricted to the patients in keep_pat (boolean, per patient), and the matching rows."""
    rows = keep_pat[ts.rp]
    new_id = np.cumsum(keep_pat) - 1
    sub = E.TargetSet(ts.y[rows], new_id[ts.rp[rows]], ts.t[rows], ts.septic[keep_pat], ts.onset[keep_pat], ts.nb)
    return (sub, *[np.asarray(v)[rows] for v in vectors])


def window_detected(ts: E.TargetSet, s, thr) -> np.ndarray:
    lead = ts.onset[ts.rp] - ts.t                         # hours before onset (septic patients)
    hit = (np.asarray(s) >= thr) & (lead >= 1) & (lead <= WINDOW_H)
    return np.add.reduceat(hit.astype("float64"), ts.pstarts) > 0


def suppressed_counts(ts: E.TargetSet, s, thr) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(s) >= thr)
    n = np.zeros(ts.P)
    last_p, last_t = -1, -np.inf
    for p, t in zip(ts.rp[idx].tolist(), ts.t[idx].tolist()):
        if p != last_p:
            last_p, last_t = p, -np.inf
        if t - last_t >= SUPPRESS_H:
            n[p] += 1
            last_t = t
    return n


def extra_metrics(ts, det, nsup, c):
    """Window sensitivity and suppressed alerts per 100 patient-days under patient weights c."""
    cs = c * ts.septic
    wsens = (cs * det).sum() / cs.sum()
    a100s = 100.0 * (c * nsup).sum() / ((c * ts.hours).sum() / 24.0)
    return np.array([wsens, a100s])


def draws(P: int, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, P, P), minlength=P).astype("float64")


def job_window(model, H, S, ts, preds, thr, n_boot, seed):
    """All arms, internal and transfer, on target hospital H (paired bootstrap across arms)."""
    arms = sorted({k[1] for k in preds if k[0] == model and k[3] == H})
    cfgs = []
    for arm in arms:
        cfgs.append((arm, f"internal_{H}", preds[(model, arm, H, H)], thr[(model, arm, H)]))
        cfgs.append((arm, f"{S}->{H}", preds[(model, arm, S, H)], thr[(model, arm, S)]))
    stats = [(window_detected(ts, s, t), suppressed_counts(ts, s, t)) for _, _, s, t in cfgs]
    point = np.array([extra_metrics(ts, d, n, np.ones(ts.P)) for d, n in stats])
    boot = np.array([[extra_metrics(ts, d, n, c) for d, n in stats] for c in draws(ts.P, n_boot, seed)])
    lo, hi = E.ci(boot)
    rows = []
    for j, (arm, setting, _, t) in enumerate(cfgs):
        rows.append({"model": model, "arm": arm, "setting": setting, "test_hospital": H, "threshold": t,
                     "window_h": WINDOW_H, "suppress_h": SUPPRESS_H,
                     "window_sensitivity": point[j, 0], "window_sensitivity_ci_low": lo[j, 0],
                     "window_sensitivity_ci_high": hi[j, 0],
                     "alerts_per_100pd_suppressed": point[j, 1], "alerts_per_100pd_suppressed_ci_low": lo[j, 1],
                     "alerts_per_100pd_suppressed_ci_high": hi[j, 1]})
    # paired differences VM-V and VMf-VM of window sensitivity, within each setting
    for setting in dict.fromkeys(c[1] for c in cfgs):
        for a1, a0 in [("VM", "V"), ("VMf", "VM"), ("VL", "V")]:
            i = [k for k, c in enumerate(cfgs) if c[0] == a1 and c[1] == setting]
            k0 = [k for k, c in enumerate(cfgs) if c[0] == a0 and c[1] == setting]
            if not i or not k0:
                continue
            d_p, d_b = point[i[0]] - point[k0[0]], boot[:, i[0]] - boot[:, k0[0]]
            dlo, dhi = E.ci(d_b)
            rows.append({"model": model, "arm": f"{a1}-{a0}", "setting": setting, "test_hospital": H,
                         "window_h": WINDOW_H, "suppress_h": SUPPRESS_H,
                         "window_sensitivity": d_p[0], "window_sensitivity_ci_low": dlo[0],
                         "window_sensitivity_ci_high": dhi[0],
                         "alerts_per_100pd_suppressed": d_p[1], "alerts_per_100pd_suppressed_ci_low": dlo[1],
                         "alerts_per_100pd_suppressed_ci_high": dhi[1]})
    return rows


def job_recal(model, H, S, ts, preds, thr, target_sens, n_boot, seed):
    """Transfer S->H: split H's patients in two halves (stratified by sepsis), fit on half 1, test on half 2."""
    rng = np.random.default_rng(seed)
    half1 = np.zeros(ts.P, bool)
    for sep in (True, False):
        p = np.flatnonzero(ts.septic == sep)
        half1[rng.choice(p, size=len(p) // 2, replace=False)] = True
    rows = []
    for arm in RECAL_ARMS:
        key = (model, arm, S, H)
        if key not in preds:
            continue
        s = preds[key]
        ts1, s1 = subset(ts, half1, s)
        ts2, s2 = subset(ts, ~half1, s)
        a = E.fit_citl(E._logit(s1), ts1.y, np.ones(len(s1)))
        r1, r2 = expit(a + E._logit(s1)), expit(a + E._logit(s2))
        thr_local = E.threshold_at_sensitivity(ts1, r1, target_sens)
        variants = [("source", s2, thr[(model, arm, S)]), ("local", r2, thr_local)]
        vecs = [E.ScoreVector(ts2, v, t) for _, v, t in variants]
        extra = [(window_detected(ts2, v, t), suppressed_counts(ts2, v, t)) for _, v, t in variants]
        ones = np.ones(ts2.P)
        point = np.array([np.r_[vec.metrics(ones), extra_metrics(ts2, d, n, ones)] for vec, (d, n) in zip(vecs, extra)])
        boot = np.array([[np.r_[vec.metrics(c, newton_iters=2), extra_metrics(ts2, d, n, c)]
                          for vec, (d, n) in zip(vecs, extra)] for c in draws(ts2.P, n_boot, seed + 1)])
        lo, hi = E.ci(boot)
        names = E.METRICS + ["window_sensitivity", "alerts_per_100pd_suppressed"]
        for j, (variant, _, t) in enumerate(variants):
            row = {"model": model, "arm": arm, "setting": f"{S}->{H}", "test_hospital": H, "variant": variant,
                   "threshold": t, "intercept_shift": a if variant == "local" else 0.0,
                   "n_patients_test_half": int(ts2.P), "n_septic_test_half": int(ts2.septic.sum())}
            for m_i, m in enumerate(names):
                row.update({m: point[j, m_i], f"{m}_ci_low": lo[j, m_i], f"{m}_ci_high": hi[j, m_i]})
            rows.append(row)
    return rows


def run_job(kind, model, H, S, sd, tsH, sub, thr, target_sens, n_boot):
    if kind == "window":
        return kind, job_window(model, H, S, tsH, sub, thr, n_boot, sd)
    return kind, job_recal(model, H, S, tsH, sub, thr, target_sens, n_boot, sd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--pred-file", default=None)
    p.add_argument("--tag", default="", help="raw parquet suffix, e.g. _SYNTHETIC")
    p.add_argument("--results", default="results")
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["paths"]["cache_dir"] = a.cache_dir
    cfg["run_tag"] = a.tag
    n_boot = a.n_boot or cfg["evaluation"]["n_bootstrap"]
    seed = cfg["seed"]
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    hospitals = list(cfg["hospitals"])
    ts = {h: target_set(D.add_label_info(D.load_hospital(cfg, h, None), cfg), cfg) for h in hospitals}
    pred_file = Path(a.pred_file or Path(a.cache_dir) / f"predictions{a.tag}.npz")
    z = np.load(pred_file, allow_pickle=True)
    preds = {tuple(k.split("|")): z[k].astype("float64") for k in z.files}
    for (model, arm, S, H), v in preds.items():
        assert len(v) == len(ts[H].y), (model, arm, S, H, len(v), len(ts[H].y))
    print(f"[extra] {len(preds)} prediction vectors; rows A={len(ts['A'].y)} B={len(ts['B'].y)}")

    # thresholds exactly as in run_all.py
    target_sens = cfg["threshold"]["target_patient_sensitivity"]
    thr = {}
    for (model, arm, S, H), v in preds.items():
        if S == H:
            thr[(model, arm, S)] = E.threshold_at_sensitivity(ts[S], v, target_sens)

    # check: reproduce sensitivity and alerts/100 pd of alert_burden.csv
    ab_path = res / "alert_burden.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path)
        chk = []
        for r in ab.itertuples():
            S, H = r.train_hospital, r.test_hospital
            key = (r.model, r.arm, S, H)
            if key not in preds:
                continue
            t_ = thr[(r.model, r.arm, S)]
            vec = E.ScoreVector(ts[H], preds[key], t_)
            m = vec.metrics(np.ones(ts[H].P))
            chk.append({"model": r.model, "arm": r.arm, "setting": r.setting,
                        "threshold_diff": t_ - r.threshold,
                        "sensitivity_diff": m[E.METRICS.index("sensitivity")] - r.sensitivity,
                        "alerts_diff": m[E.METRICS.index("alerts_per_100pd")] - r.alerts_per_100pd})
        chk = pd.DataFrame(chk)
        chk.to_csv(res / "extra_check.csv", index=False)
        print("[extra] check against alert_burden.csv, max |diff|:",
              chk[["threshold_diff", "sensitivity_diff", "alerts_diff"]].abs().max().to_dict())

    jobs = []
    for k, (model, H) in enumerate([(m, h) for m in MODELS for h in hospitals]):
        S = [x for x in hospitals if x != H][0]
        jobs.append(("window", model, H, S, seed + 2000 + k))
        jobs.append(("recal", model, H, S, seed + 3000 + k))

    out = Parallel(n_jobs=a.jobs, backend="multiprocessing", verbose=0)(
        delayed(run_job)(kind, model, H, S, sd, ts[H],
                         {k: v for k, v in preds.items() if k[0] == model and k[3] == H},
                         thr, target_sens, n_boot)
        for kind, model, H, S, sd in jobs)
    win = [r for kind, rows in out if kind == "window" for r in rows]
    rec = [r for kind, rows in out if kind == "recal" for r in rows]
    pd.DataFrame(win).to_csv(res / "extra_window_suppression.csv", index=False)
    pd.DataFrame(rec).to_csv(res / "extra_recalibration.csv", index=False)
    info = {"n_bootstrap": n_boot, "seed": seed, "window_h": WINDOW_H, "suppress_h": SUPPRESS_H,
            "recal_arms": RECAL_ARMS, "pred_file": str(pred_file), "seconds": time.time() - t0}
    (res / "extra_run_info.json").write_text(json.dumps(info, indent=1))
    print(f"[extra] done in {(time.time() - t0) / 60:.1f} min -> {res}/extra_*.csv")


if __name__ == "__main__":
    main()
