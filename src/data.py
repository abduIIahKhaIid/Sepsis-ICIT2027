"""Load the PhysioNet/CinC 2019 training sets, attach label information, and audit the raw files.

Each hospital system is one folder of pipe-separated files, one file per patient
(training_setA = hospital A, training_setB = hospital B).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
        "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
        "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
        "PTT", "WBC", "Fibrinogen", "Platelets"]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
EXPECTED_COLUMNS = VITALS + LABS + DEMOGRAPHICS + ["SepsisLabel"]


def find_hospital_dir(raw_dir: str | Path, folder: str) -> Path:
    """Return the directory holding one hospital's .psv files (searched recursively)."""
    raw = Path(raw_dir)
    if (raw / folder).is_dir():
        return raw / folder
    hits = sorted(p for p in raw.rglob(folder) if p.is_dir())
    if not hits:
        raise FileNotFoundError(
            f"Could not find a folder named '{folder}' under '{raw}'. "
            "Download the data first (see README, step 2).")
    return hits[0]


def list_patient_files(raw_dir, folder, subset=None, seed=0):
    files = sorted(find_hospital_dir(raw_dir, folder).glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files in {find_hospital_dir(raw_dir, folder)}")
    if subset is not None and subset < len(files):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(files), size=subset, replace=False))
        files = [files[i] for i in keep]
    return files


def _read_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df = df[EXPECTED_COLUMNS]
    df.insert(0, "pid", path.stem)
    return df


def load_hospital(cfg: dict, hosp: str, subset: int | None = None) -> pd.DataFrame:
    """Read all patient files of one hospital, sorted by (pid, ICULOS). Cached as parquet."""
    folder = cfg["hospitals"][hosp]
    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = ("all" if subset is None else f"sub{subset}_seed{cfg['seed']}") + cfg.get("run_tag", "")
    cache = cache_dir / f"raw_{hosp}_{tag}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        print(f"[data] {hosp}: loaded cache {cache} ({df['pid'].nunique()} patients)")
        return df

    files = list_patient_files(cfg["paths"]["raw_dir"], folder, subset, cfg["seed"])
    t0 = time.time()
    parts = []
    for i, f in enumerate(files, 1):
        parts.append(_read_one(f))
        if i % 5000 == 0:
            print(f"[data] {hosp}: read {i}/{len(files)} files ({time.time() - t0:.0f}s)")
    df = pd.concat(parts, ignore_index=True)
    num_cols = [c for c in EXPECTED_COLUMNS]
    df[num_cols] = df[num_cols].astype("float32")
    df = df.sort_values(["pid", "ICULOS"], kind="mergesort").reset_index(drop=True)
    dup = df.duplicated(["pid", "ICULOS"]).sum()
    if dup:
        print(f"[data] WARNING {hosp}: {dup} duplicated (pid, ICULOS) rows; keeping the first")
        df = df.drop_duplicates(["pid", "ICULOS"], keep="first").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    print(f"[data] {hosp}: {len(files)} files, {len(df)} rows in {time.time() - t0:.0f}s -> {cache}")
    return df


def add_label_info(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add septic flag, onset hour, and the evaluation-row mask.

    onset_h = (ICULOS of the first SepsisLabel=1 row) + onset_offset_h.
    eval_row = all hours of non-septic patients; hours with ICULOS < onset_h for septic patients
    (if drop_post_onset_hours is true).
    """
    off = cfg["label"]["onset_offset_h"]
    pid = df["pid"]
    df["septic"] = df.groupby(pid, sort=False)["SepsisLabel"].transform("max").astype(bool)
    first_lab = df["ICULOS"].where(df["SepsisLabel"] == 1).groupby(pid, sort=False).transform("min")
    df["onset_h"] = (first_lab + off).astype("float32")
    if cfg["label"]["drop_post_onset_hours"]:
        df["eval_row"] = (~df["septic"]) | (df["ICULOS"] < df["onset_h"])
    else:
        df["eval_row"] = True
    return df


def audit(dfs: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Data audit computed from the files actually loaded."""
    rows = []
    for hosp, df in dfs.items():
        g = df.groupby("pid", sort=False)
        hours = g.size()
        septic = g["SepsisLabel"].max().astype(bool)
        first_row_label = g["SepsisLabel"].first()
        n_pat, n_sep = len(hours), int(septic.sum())
        ev = df[df["eval_row"]]

        def add(var, stat, val, section="cohort"):
            rows.append({"hospital": hosp, "section": section, "variable": var,
                         "statistic": stat, "value": float(val)})

        add("patients", "count", n_pat)
        add("septic_patients", "count", n_sep)
        add("septic_patients", "prevalence", n_sep / n_pat)
        add("hours_per_patient", "mean", hours.mean())
        add("hours_per_patient", "median", hours.median())
        add("hours_per_patient", "q1", hours.quantile(0.25))
        add("hours_per_patient", "q3", hours.quantile(0.75))
        add("hours_per_patient", "min", hours.min())
        add("hours_per_patient", "max", hours.max())
        add("hours", "total", len(df))
        add("hours_label1", "fraction_all_rows", df["SepsisLabel"].mean())
        add("septic_with_label_at_first_row", "count", int((first_row_label[septic] == 1).sum()))
        add("evaluated_hours", "total", len(ev))
        add("evaluated_hours_label1", "fraction", ev["SepsisLabel"].mean())
        add("post_onset_hours_dropped", "total", len(df) - len(ev))
        for v in VITALS + LABS + DEMOGRAPHICS:
            add(v, "missing_rate_rows", df[v].isna().mean(), section="missing_rate")
            ever = df[v].notna().groupby(df["pid"], sort=False).any()
            add(v, "never_measured_patients_fraction", (~ever).mean(), section="missing_rate")
    return pd.DataFrame(rows)
