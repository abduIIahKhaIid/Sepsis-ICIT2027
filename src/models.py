"""Logistic regression and XGBoost with patient-grouped CV, light XGBoost tuning, and full-source fits.

All splits are made over patients, never over rows.
"""
from __future__ import annotations

import shutil

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------- splits

def patient_folds(septic_pat: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Fold id (0..n_splits-1) for every patient, stratified by septic status."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.empty(len(septic_pat), dtype=int)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(septic_pat)), septic_pat)):
        fold[te] = k
    return fold


def inner_split(train_pat: np.ndarray, septic_pat: np.ndarray, frac: float, seed: int):
    """Split training patients into (fit, early-stopping validation) patients, stratified."""
    rng = np.random.default_rng(seed)
    val = []
    for s in (True, False):
        p = train_pat[septic_pat[train_pat] == s]
        n = max(1, int(round(frac * len(p)))) if len(p) > 1 else 0
        val.append(rng.choice(p, size=n, replace=False) if n else np.array([], int))
    val = np.concatenate(val)
    fit = np.setdiff1d(train_pat, val)
    return fit, val


def rows_of(patients: np.ndarray, row_patient: np.ndarray) -> np.ndarray:
    mask = np.zeros(row_patient.max() + 1, dtype=bool)
    mask[patients] = True
    return np.flatnonzero(mask[row_patient])


# ----------------------------------------------------------------------------- models

def detect_device(pref: str) -> str:
    if pref in ("cpu", "cuda"):
        return pref
    try:
        has_cuda_build = bool(xgb.build_info().get("USE_CUDA", False))
    except Exception:
        has_cuda_build = False
    return "cuda" if (has_cuda_build and shutil.which("nvidia-smi")) else "cpu"


class LogRegModel:
    def __init__(self, cfg: dict, seed: int):
        p = cfg["models"]["logreg"]
        self.pipe = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=p["max_iter"],
                               solver="lbfgs", random_state=seed),
        )

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipe.fit(X, y)
        return self

    def predict(self, X):
        return self.pipe.predict_proba(X)[:, 1]


class XGBModel:
    def __init__(self, cfg: dict, params: dict, seed: int, device: str):
        c = cfg["models"]["xgboost"]
        self.impute = c["missing_values"] == "impute"
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True) if self.impute else None
        self.clf = xgb.XGBClassifier(
            n_estimators=c["n_estimators_max"], early_stopping_rounds=c["early_stopping_rounds"],
            eval_metric="logloss", random_state=seed, n_jobs=c["n_jobs"], device=device,
            **c["fixed"], **params)

    def _tx(self, X, fit=False):
        if not self.impute:
            return X
        return self.imputer.fit_transform(X) if fit else self.imputer.transform(X)

    def fit(self, X, y, X_val, y_val):
        Xt = self._tx(X, fit=True)
        self.clf.fit(Xt, y, eval_set=[(self._tx(X_val), y_val)], verbose=False)
        return self

    @property
    def best_iteration(self):
        return int(self.clf.best_iteration)

    def predict(self, X):
        """Predict on the CPU with the best iteration (avoids a device-mismatch copy to the GPU)."""
        booster = self.clf.get_booster()
        booster.set_param({"device": "cpu"})
        Xt = np.ascontiguousarray(self._tx(X), dtype=np.float32)
        return booster.inplace_predict(Xt, iteration_range=(0, self.best_iteration + 1))

    def total_gain(self, colnames):
        score = self.clf.get_booster().get_score(importance_type="total_gain")
        return {colnames[int(k[1:])]: v for k, v in score.items()}


def make_model(kind, cfg, params, seed, device):
    return LogRegModel(cfg, seed) if kind == "logreg" else XGBModel(cfg, params, seed, device)


def _fit_on_patients(kind, X, y, row_patient, septic_pat, train_pat, cfg, params, seed, device):
    if kind == "logreg":
        r = rows_of(train_pat, row_patient)
        return make_model(kind, cfg, params, seed, device).fit(X[r], y[r])
    fit_p, val_p = inner_split(train_pat, septic_pat, cfg["cv"]["inner_val_fraction"], seed)
    rf, rv = rows_of(fit_p, row_patient), rows_of(val_p, row_patient)
    return make_model(kind, cfg, params, seed, device).fit(X[rf], y[rf], X[rv], y[rv])


def oof_predict(kind, X, y, row_patient, septic_pat, fold_pat, cfg, params, seed, device):
    """Out-of-fold predictions for every row; folds are over patients."""
    oof = np.full(len(y), np.nan)
    iters = []
    for k in np.unique(fold_pat):
        train_pat = np.flatnonzero(fold_pat != k)
        test_rows = rows_of(np.flatnonzero(fold_pat == k), row_patient)
        m = _fit_on_patients(kind, X, y, row_patient, septic_pat, train_pat, cfg, params, seed + k, device)
        oof[test_rows] = m.predict(X[test_rows])
        if kind == "xgboost":
            iters.append(m.best_iteration)
    assert not np.isnan(oof).any()
    return oof, iters


def tune_xgb(X, y, row_patient, septic_pat, cfg, seed, device):
    """Light grid search on the source hospital only; returns (best_params, table rows)."""
    folds = patient_folds(septic_pat, cfg["cv"]["tuning_folds"], seed + 101)
    table = []
    for params in cfg["models"]["xgboost"]["grid"]:
        losses, iters = [], []
        for k in range(cfg["cv"]["tuning_folds"]):
            train_pat = np.flatnonzero(folds != k)
            te = rows_of(np.flatnonzero(folds == k), row_patient)
            m = _fit_on_patients("xgboost", X, y, row_patient, septic_pat, train_pat, cfg, params,
                                 seed + 200 + k, device)
            losses.append(log_loss(y[te], np.clip(m.predict(X[te]), 1e-7, 1 - 1e-7)))
            iters.append(m.best_iteration)
        table.append({**params, "mean_logloss": float(np.mean(losses)),
                      "mean_best_iteration": float(np.mean(iters))})
    best = min(table, key=lambda r: r["mean_logloss"])
    best_params = {k: best[k] for k in cfg["models"]["xgboost"]["grid"][0]}
    return best_params, table


def fit_full(kind, X, y, row_patient, septic_pat, cfg, params, seed, device):
    """Model trained on all source patients (inner patient hold-out only for early stopping)."""
    all_pat = np.arange(len(septic_pat))
    return _fit_on_patients(kind, X, y, row_patient, septic_pat, all_pat, cfg, params, seed + 999, device)
