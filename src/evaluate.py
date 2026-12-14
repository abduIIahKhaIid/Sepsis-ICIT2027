"""Metrics, thresholds, and the patient-level bootstrap.

Hour-level metrics (on evaluated hours): AUROC, AUPRC (average precision), Brier, ECE (equal-width
bins), calibration slope, calibration-in-the-large (CITL, slope fixed at 1), observed/expected ratio.

Patient-level threshold metrics (a patient alerts if any evaluated hour has score >= threshold;
for septic patients all evaluated hours are before onset, so an alert = detection):
sensitivity, specificity, PPV, alerts per 100 patient-days (every evaluated hour at or above the
threshold counts as one alert; no suppression), median lead time (onset_h - first alert hour, among
detected septic patients), fraction of evaluated hours alerting, and sensitivity after label-free
alert-rate matching (transfer settings only).

Bootstrap: patients are resampled with replacement; every row of a resampled patient gets that
patient's count as its weight. All score vectors evaluated on the same target hospital share the
same resamples, so differences between arms and between settings are paired.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.special import expit, ndtr

HOUR_METRICS = ["auroc", "auprc", "brier", "ece", "cal_slope", "citl", "oe_ratio"]
PAT_METRICS = ["sensitivity", "specificity", "ppv", "alerts_per_100pd", "median_lead_h",
               "alert_rate_hours", "sensitivity_matched"]
METRICS = HOUR_METRICS + PAT_METRICS


# ----------------------------------------------------------------------------- target set

class TargetSet:
    """Evaluated rows of one hospital, sorted by patient then hour; patients indexed 0..P-1."""

    def __init__(self, y, row_patient, iculos, septic_pat, onset_pat, ece_bins=10):
        self.y = np.asarray(y, dtype="float64")
        self.rp = np.asarray(row_patient)
        self.t = np.asarray(iculos, dtype="float64")
        self.septic = np.asarray(septic_pat, dtype=bool)
        self.onset = np.asarray(onset_pat, dtype="float64")
        self.P = len(self.septic)
        self.nb = ece_bins
        if np.any(np.diff(self.rp) < 0):
            raise ValueError("rows must be sorted by patient")
        self.pstarts = np.r_[0, np.flatnonzero(np.diff(self.rp)) + 1]
        if len(self.pstarts) != self.P or self.rp[0] != 0:
            raise ValueError("every patient needs at least one evaluated row")
        self.hours = np.diff(np.r_[self.pstarts, len(self.rp)]).astype("float64")

    def patient_max(self, s):
        return np.maximum.reduceat(np.asarray(s, "float64"), self.pstarts)


# ----------------------------------------------------------------------------- thresholds

def threshold_at_sensitivity(ts: TargetSet, scores, target_sens: float) -> float:
    """Largest threshold whose patient-level sensitivity is >= target_sens."""
    m = np.sort(ts.patient_max(scores)[ts.septic])[::-1]
    k = int(np.ceil(target_sens * len(m))) - 1
    return float(m[max(k, 0)])


def alert_rate(scores, thr) -> float:
    return float(np.mean(np.asarray(scores) >= thr))


def matched_threshold(target_scores, rate: float) -> float:
    """Threshold on unlabeled target scores giving (about) the requested hourly alert rate."""
    s = np.sort(np.asarray(target_scores, "float64"))[::-1]
    k = int(np.ceil(rate * len(s))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


# ----------------------------------------------------------------------------- calibration fits

def _logit(p):
    p = np.clip(np.asarray(p, "float64"), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_slope(lp, y, w, a=0.0, b=1.0, iters=25, tol=1e-10):
    for _ in range(iters):
        mu = expit(a + b * lp)
        r = w * (y - mu)
        s = w * mu * (1 - mu)
        g0, g1 = r.sum(), (r * lp).sum()
        h00, h01, h11 = s.sum(), (s * lp).sum(), (s * lp * lp).sum()
        det = h00 * h11 - h01 * h01
        if det <= 0:
            return np.nan, np.nan
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < tol:
            break
    return a, b


def fit_citl(lp, y, w, a=0.0, iters=25, tol=1e-10):
    for _ in range(iters):
        mu = expit(a + lp)
        h = (w * mu * (1 - mu)).sum()
        if h <= 0:
            return np.nan
        da = (w * (y - mu)).sum() / h
        a += da
        if abs(da) < tol:
            break
    return a


# ----------------------------------------------------------------------------- one score vector

class ScoreVector:
    def __init__(self, ts: TargetSet, scores, thr: float, thr_matched: float | None = None):
        s = np.asarray(scores, "float64")
        if s.shape != ts.y.shape:
            raise ValueError("score vector does not match target rows")
        self.ts, self.s, self.thr, self.thr_matched = ts, s, thr, thr_matched
        self.order = np.argsort(-s, kind="mergesort")
        ss = s[self.order]
        self.gstarts = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1]
        self.y_sorted = ts.y[self.order]
        self.rp_sorted = ts.rp[self.order]
        self.lp = _logit(s)
        self.bin = np.minimum((s * ts.nb).astype(int), ts.nb - 1)
        ones = np.ones(len(s))
        self.a0, self.b0 = fit_slope(self.lp, ts.y, ones)
        self.c0 = fit_citl(self.lp, ts.y, ones)
        self._patient_alerts()

    def _alerts(self, thr):
        ts = self.ts
        alert = self.s >= thr
        n_alert = np.add.reduceat(alert.astype("float64"), ts.pstarts)
        first_t = np.minimum.reduceat(np.where(alert, ts.t, np.inf), ts.pstarts)
        return n_alert, n_alert > 0, first_t

    def _patient_alerts(self):
        ts = self.ts
        self.n_alert, self.any, first_t = self._alerts(self.thr)
        det = ts.septic & self.any
        lead = np.where(det, ts.onset - first_t, np.nan)
        idx = np.flatnonzero(det)
        self.lead_idx = idx[np.argsort(lead[idx], kind="mergesort")]
        self.lead_sorted = lead[self.lead_idx]
        self.any_m = self._alerts(self.thr_matched)[1] if self.thr_matched is not None else None

    # -- metrics under patient weights c (counts); c = ones gives the point estimate
    def metrics(self, c: np.ndarray, newton_iters: int | None = None) -> np.ndarray:
        ts = self.ts
        w = c[ts.rp]
        ws = c[self.rp_sorted]
        wp = ws * self.y_sorted
        wn = ws - wp
        gp = np.add.reduceat(wp, self.gstarts)
        gn = np.add.reduceat(wn, self.gstarts)
        P, N = gp.sum(), gn.sum()
        tp, fp = np.cumsum(gp), np.cumsum(gn)
        auroc = (gn * (tp - 0.5 * gp)).sum() / (P * N) if P > 0 and N > 0 else np.nan
        den = tp + fp
        prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
        auprc = (gp * prec).sum() / P if P > 0 else np.nan
        W = w.sum()
        y, s = ts.y, self.s
        brier = (w * (s - y) ** 2).sum() / W
        sy = np.bincount(self.bin, weights=w * y, minlength=ts.nb)
        sp = np.bincount(self.bin, weights=w * s, minlength=ts.nb)
        ece = np.abs(sy - sp).sum() / W
        oe = sy.sum() / sp.sum()
        if newton_iters is None:
            a, b = self.a0, self.b0
            citl = self.c0
        else:
            a, b = fit_slope(self.lp, y, w, self.a0, self.b0, iters=newton_iters, tol=0)
            citl = fit_citl(self.lp, y, w, self.c0, iters=newton_iters, tol=0)

        sep = ts.septic
        cs, cn = c * sep, c * (~sep)
        sens = (cs * self.any).sum() / cs.sum() if cs.sum() > 0 else np.nan
        spec = (cn * (~self.any)).sum() / cn.sum() if cn.sum() > 0 else np.nan
        alerted = (c * self.any).sum()
        ppv = (cs * self.any).sum() / alerted if alerted > 0 else np.nan
        pdays = (c * ts.hours).sum() / 24.0
        a100 = 100.0 * (c * self.n_alert).sum() / pdays
        arate = (c * self.n_alert).sum() / (c * ts.hours).sum()
        lw = np.cumsum(c[self.lead_idx])
        med = self.lead_sorted[np.searchsorted(lw, lw[-1] / 2.0)] if len(lw) and lw[-1] > 0 else np.nan
        if self.any_m is not None and cs.sum() > 0:
            sens_m = (cs * self.any_m).sum() / cs.sum()
        else:
            sens_m = np.nan
        return np.array([auroc, auprc, brier, ece, b, citl, oe,
                         sens, spec, ppv, a100, med, arate, sens_m])

    def calibration_bins(self, kind: str = "equal_width"):
        """Per-bin counts, mean predicted risk and observed rate.

        equal_width: the ECE bins on [0, 1]. quantile: deciles of predicted risk (used for the
        reliability plots, because hourly risks are concentrated near zero).
        """
        ts = self.ts
        if kind == "equal_width":
            b, nb = self.bin, ts.nb
            lower = np.arange(nb) / nb
            upper = (np.arange(nb) + 1) / nb
        else:
            edges = np.unique(np.quantile(self.s, np.linspace(0, 1, ts.nb + 1)))
            b = np.clip(np.searchsorted(edges, self.s, side="right") - 1, 0, len(edges) - 2)
            nb = len(edges) - 1
            lower, upper = edges[:-1], edges[1:]
        n = np.bincount(b, minlength=nb)
        sp = np.bincount(b, weights=self.s, minlength=nb)
        sy = np.bincount(b, weights=ts.y, minlength=nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            return lower, upper, n, sp / n, sy / n


# ----------------------------------------------------------------------------- bootstrap

def run_bootstrap(ts: TargetSet, vectors: list[ScoreVector], n_boot: int, seed: int,
                  newton_iters: int = 2):
    """Point estimates (n_vec, n_metrics) and bootstrap draws (n_boot, n_vec, n_metrics)."""
    ones = np.ones(ts.P)
    point = np.stack([v.metrics(ones) for v in vectors])
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(vectors), len(METRICS)))
    for b in range(n_boot):
        c = np.bincount(rng.integers(0, ts.P, ts.P), minlength=ts.P).astype("float64")
        for j, v in enumerate(vectors):
            boot[b, j] = v.metrics(c, newton_iters=newton_iters)
    return point, boot


def ci(draws: np.ndarray):
    """Percentile 95% interval; NaN where every draw is NaN (e.g. matched sensitivity, internal)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return lo, hi


# ----------------------------------------------------------------------------- hypothesis tests

def boot_pvalues(point: np.ndarray, draws: np.ndarray):
    """Two-sided p-values for H0: difference = 0, from paired bootstrap draws (n_boot, n_metrics).

    p_boot: Wald test with the bootstrap standard error, 2 * Phi(-|estimate / SE|); not bounded by n_boot.
    p_percentile: percentile-bootstrap test, 2 * min(P(d <= 0), P(d >= 0)) with the +1 correction;
    its smallest possible value is about 2 / (n_boot + 1).
    NaN where the difference is undefined (e.g. matched sensitivity on internal settings).
    """
    point = np.asarray(point, "float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        se = np.nanstd(draws, axis=0, ddof=1)
        z = np.where(se > 0, point / se, np.nan)
        p_boot = 2.0 * ndtr(-np.abs(z))
        n = np.sum(np.isfinite(draws), axis=0)
        le = np.sum(draws <= 0, axis=0)
        ge = np.sum(draws >= 0, axis=0)
        p_pct = np.minimum(1.0, 2.0 * np.minimum((1 + le) / (n + 1), (1 + ge) / (n + 1)))
    bad = ~np.isfinite(point) | (n == 0)
    p_boot[bad], p_pct[bad] = np.nan, np.nan
    return p_boot, p_pct


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error); NaN entries are ignored and stay NaN."""
    p = np.asarray(p, "float64")
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="mergesort")]
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out[order] = np.minimum(adj, 1.0)
    return out
