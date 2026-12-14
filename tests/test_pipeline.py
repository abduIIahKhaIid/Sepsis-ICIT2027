"""Unit checks: no temporal leakage in features, strict arm nesting, metric correctness.

Run:  python -m pytest -q tests/   (or: python tests/test_pipeline.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as E  # noqa: E402
from src import features as F  # noqa: E402
from tests.make_synthetic_data import make_patient  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config.yaml"))


def _synthetic_df(n=60, seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        d = make_patient(rng, rng.random() < 0.3, 0.1, 0.1)
        d.insert(0, "pid", f"p{i:04d}")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_no_future_information():
    """Features at hour t must not change when hours after t are deleted."""
    df = _synthetic_df()
    X_full, _ = F.build_features(df, CFG)
    rng = np.random.default_rng(0)
    cut = df.groupby("pid")["ICULOS"].transform(lambda s: rng.integers(1, s.max() + 1))
    keep = df["ICULOS"] <= cut
    df_cut = df[keep].reset_index(drop=True)
    X_cut, _ = F.build_features(df_cut, CFG)
    a = X_full[keep.to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, X_cut, check_dtype=False)


def test_arms_nested():
    _, groups = F.build_features(_synthetic_df(10), CFG)
    shared = ["Lactate", "WBC", "Creatinine"]
    s = {arm: set(F.arm_columns(groups, arm, False, shared)) for arm in F.ARMS}
    assert s["V"] < s["VM"] and s["V"] < s["VL"]
    assert s["VLM"] == s["VM"] | s["VL"]
    assert s["VLM"] - s["VL"] == s["VM"] - s["V"]          # same M features
    assert not any(c.startswith("lab__") for c in s["VM"])   # no lab values in VM
    assert not any(c.startswith("labM_") for c in s["VL"])   # no M features in VL
    # v5 secondary arms
    assert s["VMn"] | s["VMh"] | s["VMc"] == s["VM"]
    for arm in ("VMn", "VMh", "VMc", "VMf"):
        assert s["V"] < s[arm] <= s["VM"]
    assert {F.lab_of(c) for c in s["VMf"] - s["V"]} == set(shared)
    assert len(s["VMf"] - s["V"]) == 3 * len(shared)
    assert s["VLMf"] - s["VL"] == s["VMf"] - s["V"]


def test_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    P = 400
    hours = rng.integers(1, 30, P)
    rp = np.repeat(np.arange(P), hours)
    septic = rng.random(P) < 0.2
    y = (septic[rp] & (rng.random(len(rp)) < 0.3)).astype(float)
    s = np.clip(rng.random(len(rp)) * 0.5 + 0.4 * y, 0, 1).round(2)   # rounding creates ties
    t = np.concatenate([np.arange(1, h + 1) for h in hours]).astype(float)
    onset = np.where(septic, hours + 3.0, np.nan)
    ts = E.TargetSet(y, rp, t, septic, onset)
    v = E.ScoreVector(ts, s, thr=0.6)
    c = np.bincount(rng.integers(0, P, P), minlength=P).astype(float)
    m = dict(zip(E.METRICS, v.metrics(c, newton_iters=None)))
    w = c[rp]
    assert np.isclose(m["auroc"], roc_auc_score(y, s, sample_weight=w))
    assert np.isclose(m["auprc"], average_precision_score(y, s, sample_weight=w))
    assert np.isclose(m["brier"], brier_score_loss(y, s, sample_weight=w))
    # threshold gives >= requested patient sensitivity
    thr = E.threshold_at_sensitivity(ts, s, 0.8)
    v2 = E.ScoreVector(ts, s, thr)
    assert dict(zip(E.METRICS, v2.metrics(np.ones(P))))["sensitivity"] >= 0.8


if __name__ == "__main__":
    test_no_future_information()
    test_arms_nested()
    test_metrics_match_sklearn()
    print("all tests passed")
