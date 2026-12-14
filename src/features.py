"""Hourly features that use only data up to and including hour t (no back-fill, no stay-level stats).

Feature groups
--------------
vital_values   : last observed value of each vital sign (forward fill within patient)
vital_rolling  : mean / min / max of raw vital values over the last w hours, and
                 delta = ffill(t) - ffill(t - w)
demographics   : Age, Gender
lab_values     : last observed value of each lab (forward fill within patient)
lab_process    : per lab, never_measured (0/1), hours since last measurement (capped),
                 number of measurements so far          [the "M" features]
vital_process  : same three features for vitals (only if features.vital_process_features)

Primary arms (strictly nested; VLM = VM + lab_values = VL + lab_process):
V = vital_values + vital_rolling + demographics
VM = V + lab_process
VL = V + lab_values
VLM = V + lab_values + lab_process

Secondary arms (v5):
VMn, VMh, VMc = V + one component of lab_process (never measured / hours since last / count so far)
VMf  = V + lab_process restricted to "shared-practice" labs (label-free practice-shift filter)
VLMf = VL + lab_process restricted to "shared-practice" labs
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PRIMARY_ARMS = ["V", "VM", "VL", "VLM"]
SECONDARY_ARMS = ["VMn", "VMh", "VMc", "VMf", "VLMf"]
ARMS = PRIMARY_ARMS + SECONDARY_ARMS
M_COMPONENT = {"VMn": "never", "VMh": "hsince", "VMc": "count"}
VALUE_GROUPS = ["vital_values", "vital_rolling", "demographics", "lab_values"]


def group_shift(arr: np.ndarray, codes: np.ndarray, k: int) -> np.ndarray:
    """Shift a 1-D array down by k rows within each patient (NaN where the shift crosses patients)."""
    out = np.full(arr.shape, np.nan, dtype="float64")
    if k == 0:
        return arr.astype("float64", copy=True)
    if k >= len(arr):
        return out
    same = codes[k:] == codes[:-k]
    tgt = out[k:]
    tgt[same] = arr[:-k][same]
    return out


def _process_features(df: pd.DataFrame, cols: list[str], codes: np.ndarray, cap: float, prefix: str):
    t = df["ICULOS"].to_numpy("float64")
    out = {}
    for c in cols:
        obs = df[c].notna()
        last_t = pd.Series(np.where(obs, t, np.nan)).groupby(codes, sort=False).ffill().to_numpy()
        never = np.isnan(last_t)
        hs = np.where(never, cap, np.minimum(t - last_t, cap))
        cnt = obs.astype("int32").groupby(codes, sort=False).cumsum().to_numpy()
        out[f"{prefix}never__{c}"] = never.astype("float32")
        out[f"{prefix}hsince__{c}"] = hs.astype("float32")
        out[f"{prefix}count__{c}"] = cnt.astype("float32")
    return out


def build_features(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Return (X, groups) for all rows of df. df must be sorted by (pid, ICULOS)."""
    v = cfg["variables"]
    vitals, labs, demo = v["vitals"], v["labs"], v["demographics"]
    w = int(cfg["features"]["rolling_window_h"])
    cap = float(cfg["features"]["hours_since_cap_h"])
    codes = pd.factorize(df["pid"], sort=False)[0]
    assert np.all(np.diff(codes) >= 0), "df must be sorted by pid"

    feats: dict[str, np.ndarray] = {}
    groups: dict[str, list[str]] = {g: [] for g in
                                    ["vital_values", "vital_rolling", "demographics",
                                     "lab_values", "lab_process", "vital_process"]}

    ff_vit = df[vitals].groupby(codes, sort=False).ffill()
    for c in vitals:
        name = f"vit__{c}"
        feats[name] = ff_vit[c].to_numpy("float32")
        groups["vital_values"].append(name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for c in vitals:
            raw = df[c].to_numpy("float64")
            stack = np.column_stack([group_shift(raw, codes, k) for k in range(w)])
            for stat, fn in (("mean", np.nanmean), ("min", np.nanmin), ("max", np.nanmax)):
                name = f"roll{w}_{stat}__{c}"
                feats[name] = fn(stack, axis=1).astype("float32")
                groups["vital_rolling"].append(name)
            ff = ff_vit[c].to_numpy("float64")
            name = f"delta{w}__{c}"
            feats[name] = (ff - group_shift(ff, codes, w)).astype("float32")
            groups["vital_rolling"].append(name)

    ff_demo = df[demo].groupby(codes, sort=False).ffill()
    for c in demo:
        name = f"demo__{c}"
        feats[name] = ff_demo[c].to_numpy("float32")
        groups["demographics"].append(name)

    ff_lab = df[labs].groupby(codes, sort=False).ffill()
    for c in labs:
        name = f"lab__{c}"
        feats[name] = ff_lab[c].to_numpy("float32")
        groups["lab_values"].append(name)

    lp = _process_features(df, labs, codes, cap, "labM_")
    feats.update(lp)
    groups["lab_process"] = list(lp)

    if cfg["features"]["vital_process_features"]:
        vp = _process_features(df, vitals, codes, cap, "vitM_")
        feats.update(vp)
        groups["vital_process"] = list(vp)

    X = pd.DataFrame(feats, index=df.index)
    return X, groups


def arm_groups(arm: str, vital_process: bool) -> list[str]:
    """Feature groups of a primary arm (secondary arms are VM or VLM with a column filter)."""
    base = ["vital_values", "vital_rolling", "demographics"] + (["vital_process"] if vital_process else [])
    extra = {"V": [], "VM": ["lab_process"], "VL": ["lab_values"], "VLM": ["lab_values", "lab_process"]}
    return base + extra[arm]


def lab_of(col: str) -> str:
    """Lab name of a lab_process column, e.g. 'labM_hsince__Lactate' -> 'Lactate'."""
    return col.split("__", 1)[1]


def arm_columns(groups: dict[str, list[str]], arm: str, vital_process: bool,
                shared_labs: list[str] | None = None) -> list[str]:
    """Columns of an arm. shared_labs is needed only for VMf and VLMf."""
    if arm in PRIMARY_ARMS:
        cols = []
        for g in arm_groups(arm, vital_process):
            cols += groups[g]
        return cols
    if arm in M_COMPONENT:
        comp = M_COMPONENT[arm]
        base = arm_columns(groups, "V", vital_process)
        return base + [c for c in groups["lab_process"] if c.startswith(f"labM_{comp}__")]
    if shared_labs is None:
        raise ValueError(f"arm {arm} needs the shared_labs list")
    keep = set(shared_labs)
    parent = "V" if arm == "VMf" else "VL"
    return arm_columns(groups, parent, vital_process) + [c for c in groups["lab_process"] if lab_of(c) in keep]
