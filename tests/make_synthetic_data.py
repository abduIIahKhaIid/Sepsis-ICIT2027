"""SYNTHETIC data in the PhysioNet 2019 file format -- for software testing ONLY.

These files are random numbers. Nothing produced from them may appear in the paper.
They let the pipeline be tested (and timed) without access to the real data.

python tests/make_synthetic_data.py --out tests/synthetic_raw --patients 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import EXPECTED_COLUMNS, LABS, VITALS  # noqa: E402

BASE = {"HR": 85, "O2Sat": 97, "Temp": 37, "SBP": 120, "MAP": 80, "DBP": 60, "Resp": 18, "EtCO2": 33}


def make_patient(rng, septic, lab_rate, vit_missing):
    n = int(rng.integers(10, 70))
    t = np.arange(1, n + 1)
    onset = int(rng.integers(10, n + 6)) if septic else None
    if septic and onset > n:
        onset = n
    df = pd.DataFrame(np.nan, index=range(n), columns=EXPECTED_COLUMNS)
    drift = np.zeros(n) if not septic else np.clip((t - (onset - 12)) / 12, 0, 1.5)
    for v in VITALS:
        x = BASE[v] + rng.normal(0, 3, n) + (8 * drift if v in ("HR", "Resp") else 0)
        miss = rng.random(n) < (0.97 if v == "EtCO2" else vit_missing)
        x[miss] = np.nan
        df[v] = x
    for lab in LABS:
        p = lab_rate * (1 + 2 * drift)
        obs = rng.random(n) < np.clip(p, 0, 1)
        df.loc[obs, lab] = rng.normal(1 + drift[obs], 0.3)
    df["Age"] = rng.integers(20, 90)
    df["Gender"] = rng.integers(0, 2)
    df["Unit1"], df["Unit2"] = np.nan, np.nan
    df["HospAdmTime"] = -rng.random() * 50
    df["ICULOS"] = t
    df["SepsisLabel"] = 0
    if septic:
        df.loc[t >= onset - 6, "SepsisLabel"] = 1
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--patients", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    for folder, lab_rate, vmiss, prev, offset in [("training_setA", 0.06, 0.10, 0.09, 0),
                                                  ("training_setB", 0.12, 0.15, 0.06, 100000)]:
        d = Path(a.out) / "training" / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.patients):
            df = make_patient(rng, rng.random() < prev, lab_rate, vmiss)
            df.to_csv(d / f"p{offset + i + 1:06d}.psv", sep="|", index=False, na_rep="NaN")
    print(f"SYNTHETIC test data written to {a.out} (not real patients; for testing only)")


if __name__ == "__main__":
    main()
