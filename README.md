# sepsis-icit2027

Code for the ICIT 2027 paper on early sepsis prediction across two hospital systems (PhysioNet/CinC
Challenge 2019, training sets A and B). It tests how lab **values** and lab **measurement-process**
features (whether, when and how often a lab was measured) affect discrimination, calibration and
alert burden, within each hospital and after transfer (A→B, B→A).

**Results in this repository.** `results/` and `figures/` hold the outputs of the run reported in
the paper (run v6: full PhysioNet training sets A and B, 1,000 bootstrap resamples, Kaggle T4 GPU,
`notebooks/kaggle_run_v6.ipynb`). `paper/` holds the LaTeX source; `paper/make_tables.py` builds
every table and every number in the text from `results/` and `config.yaml`, and
`paper/provenance.md` lists each number with the file and row it came from. The PhysioNet data
are not included; download them as described below. The script in `tests/` writes _synthetic_
files only so that the code can be tested without the data; outputs from it go to folders ending
in `_SYNTHETIC` and are not results.

### Reproduce on Kaggle (the run used for the paper)

Open `notebooks/kaggle_run_v6.ipynb` on Kaggle with a GPU and internet on, and run all cells. It
writes the code, downloads the data, runs a 1,000-patient check and then the full run, and saves
`results_bundle.zip`. Comet logging is optional: it is on only if a Kaggle Secret named
`COMET_API_KEY` is attached; the key is never written to code or output.

**Extra evaluation (review round).** `extra_eval.py` re-uses the cached hourly predictions
(`cache/predictions.npz`) without refitting any model and writes `results/extra_window_suppression.csv`
(sensitivity with an alert 1-12 h before onset; alerts per 100 patient-days with 6-h suppression) and
`results/extra_recalibration.csv` (intercept-only recalibration and a local 80%-sensitivity threshold fitted
on half of the target patients, tested on the other half). It first reproduces `alert_burden.csv` as a
check (`results/extra_check.csv`). Run: `python extra_eval.py --cache-dir CACHE` (about 26 min on 4 CPUs).

**Exact repeatability.** In the paper run XGBoost trained on a GPU (`xgb_device: cuda` in
`results/run_info.json`). GPU histogram training is not guaranteed to be bit-for-bit deterministic, so a
re-run can differ slightly in the last decimals; logistic regression, the bootstrap and all tables are
deterministic given the predictions and the seed.

---

## 1. Reproduce on Google Colab (recommended)

Use the included notebook `colab_run.ipynb` (File → Upload notebook in Colab). Its cells:

1. **Runtime → Change runtime type → T4 GPU** (optional; XGBoost is faster on GPU, the rest runs on CPU).
2. Upload `sepsis-icit2027.zip` to the Colab file pane, then:

```python
!unzip -q -o sepsis-icit2027.zip -d /content
%cd /content/sepsis-icit2027
!pip install -q -r requirements.txt
```

3. **Runtime → Restart session** (once, because the pinned numpy replaces Colab's).
4. Mount Google Drive and use it for the data cache and checkpoints:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/sepsis-icit2027
!mkdir -p /content/drive/MyDrive/icit_cache
```

5. Download the data (first time only; about 40,000 small files):

```python
!pip install -q awscli
!aws s3 sync --no-sign-request --only-show-errors \
    s3://physionet-open/challenge-2019/1.0.0/training/ data/raw/training/
!ls data/raw/training/training_setA | wc -l   # expect about 20,000
!ls data/raw/training/training_setB | wc -l   # expect about 20,000
```

If the bucket path ever changes, download the `training/` folder from
https://physionet.org/content/challenge-2019/1.0.0/ and put it under `data/raw/`. 6. Optional quick test: `!python run_all.py --subset 1000 --n-boot 50 --cache-dir /content/drive/MyDrive/icit_cache` 7. Full run:

```python
!python run_all.py --cache-dir /content/drive/MyDrive/icit_cache
```

8. Download: `!zip -qr results_bundle.zip results figures`, then download the zip.

### If the run stops (Colab disconnect, session limit)

Every finished model (model × arm × source hospital) is written to
`<cache-dir>/checkpoints/` on Google Drive, together with the parsed data
(`raw_A_all.parquet`, `raw_B_all.parquet`). After a stop, repeat steps 2–4 and run step 7 again:
finished models are loaded (`loaded checkpoint` in the log) and the run continues from the next one.
The data do not need to be downloaded again. A resumed run gives exactly the same results as an
uninterrupted one (checked on synthetic data). If `config.yaml` is changed, the run refuses to reuse
old checkpoints; use a new `--cache-dir`.

Each model line in the log also prints the process memory (`RAM now ... GB, peak ... GB`).

### Expected runtime (full data, 1,000 bootstrap resamples)

From the first real Colab run (T4 GPU), source hospital A: logistic regression 80–460 s per arm
(slowest for VM and VLM, which have the 78 measurement-process features) and XGBoost 100–240 s per
arm. Logistic regression runs on the CPU only.

| Stage                                     | Approximate time  |
| ----------------------------------------- | ----------------- |
| Data loading from .psv files (first time) | 2–5 min           |
| Models, source A                          | about 30 min      |
| Models, source B                          | about 30 min      |
| Bootstrap and figures (CPU)               | about 25 min      |
| **Total on a T4 GPU runtime**             | **about 1.5–2 h** |
| Total on a CPU-only runtime               | about 2.5–3.5 h   |

Peak memory measured on a full-size synthetic dataset: about 5 GB (Colab provides about 12.7 GB).
To redo only the evaluation and figures from cached predictions:
`python run_all.py --eval-only --cache-dir /content/drive/MyDrive/icit_cache`.

## 2. Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put training_setA/ and training_setB/ under data/raw/ (see step 3 above)
python run_all.py --subset 1000 --n-boot 50   # quick test
python run_all.py                             # full run
```

Tested here on Python 3.13; all pinned packages also publish wheels for Python 3.11–3.12 (Colab).

## 3. What the pipeline does

1. **Data audit** from the files actually loaded → `results/data_audit.csv`: patients, septic
   patients, prevalence, hours per patient, missing rate per variable per hospital, number of
   septic patients labelled from their first hour, hours dropped after onset.
2. **Labels.** Onset = first hour with `SepsisLabel = 1` plus 6 h. A septic patient's hours at or
   after onset are dropped from training and evaluation (see design decision D3).
3. **Features** at hour _t_ use only data up to _t_ (forward fill only, no back-fill, no stay-level
   statistics); `tests/test_pipeline.py` checks this by deleting future hours and confirming that
   past features do not change.
4. **Arms** (strictly nested, checked in code and tests):

| Arm           | Features                                                                                                                                                                                      | Count   |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| V             | vital last values (8), vital rolling mean/min/max/delta over 6 h (32), Age, Gender                                                                                                            | 42      |
| VM            | V + lab measurement-process features: never-measured, hours since last (capped 72 h), count so far (26 labs × 3)                                                                              | 120     |
| VL            | V + lab last values (26)                                                                                                                                                                      | 68      |
| VLM           | VL + the same 78 measurement-process features as VM                                                                                                                                           | 146     |
| VMn, VMh, VMc | V + one measurement-process component (never measured / hours since last / count) for all 26 labs                                                                                             | 68 each |
| VMf           | V + measurement-process features only for labs whose never-measured fraction differs by at most 0.20 between hospitals (label-free practice filter, `features.practice_shift_max_never_diff`) | 93      |
| VLMf          | VL + the filtered measurement-process features of VMf                                                                                                                                         | 119     |

5. **Models.** Logistic regression (median imputation fit on training data, standardisation,
   unweighted, `class_weight: null` in the paper run) and XGBoost (hist; light grid over depth/min-child-weight chosen by
   held-out log loss with 3-fold patient-grouped CV on the source hospital only; early stopping on
   a 10 % patient hold-out from the training part). Fixed seeds.
6. **Settings.** Internal: 5-fold patient-grouped CV within each hospital (out-of-fold
   predictions). Transfer: model fit on all source patients, applied unchanged to the target.
7. **Thresholds.** Primary: on the source hospital's out-of-fold predictions, the largest threshold
   giving ≥ 80 % patient-level sensitivity; applied unchanged to the target. Secondary: label-free
   alert-rate matching (threshold re-set on unlabeled target scores so the hourly alert rate equals
   the source's; only sensitivity is reported).
8. **Metrics.** Hour level: AUROC, AUPRC, Brier, ECE (10 equal-width bins), calibration slope,
   calibration-in-the-large, observed/expected. Patient level: sensitivity, specificity, PPV,
   alerts per 100 patient-days, median lead time.
9. **Uncertainty.** Patient-level bootstrap (1,000 resamples), percentile 95 % CIs for every metric.
   All score vectors evaluated on the same hospital share the resamples, so arm differences
   (VM−V, VL−V, VLM−VL), transfer gaps (transfer − internal, same target patients) and gap
   differences are paired. Each contrast also gets a two-sided p-value from the bootstrap standard
   error, Holm-adjusted within each metric over all contrasts (`p_boot`, `p_holm` in
   `results/arm_differences.csv`).

## 4. Outputs

| File                                        | Content                                                                                                       |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `results/data_audit.csv`                    | cohort and missingness audit per hospital                                                                     |
| `results/main_results.csv`                  | model × arm × setting × metric, estimate and 95 % CI                                                          |
| `results/arm_differences.csv`               | paired differences: `arm_within_setting`, `transfer_gap`, `gap_difference`                                    |
| `results/alert_burden.csv`                  | threshold, sensitivity, specificity, PPV, alerts/100 patient-days, median lead time, matched-rate sensitivity |
| `results/calibration.csv`                   | reliability bins (`equal_width` = ECE bins; `quantile` = deciles used in Fig. 2)                              |
| `results/xgb_tuning.csv`                    | tuning grid results and the selected setting per source hospital and arm                                      |
| `results/feature_group_importance.csv`      | XGBoost share of total gain by feature group (VLM, full-source model)                                         |
| `results/run_info.json`                     | versions, seeds, device, thresholds, timings                                                                  |
| `figures/fig1_discrimination_by_arm.pdf`    | AUROC/AUPRC by arm, internal vs transfer                                                                      |
| `figures/fig2_reliability_transfer.pdf`     | reliability curves under transfer                                                                             |
| `figures/fig3_feature_group_importance.pdf` | feature-group importance per source hospital                                                                  |

Settings are named `internal_A`, `internal_B`, `A->B`, `B->A` (train→test).

## 5. Design decisions (please review)

- **D1 Vital measurement-process features: excluded from all four arms**
  (`features.vital_process_features: false`). Vitals are charted almost hourly, so whether and how
  often they were recorded says little about the patient but a lot about local charting practice.
  Adding them to every arm would put a site-specific signal into the V baseline and blur the
  transfer comparison, while the study question is about lab ordering. Set the flag to `true` to
  add them identically to all arms.
- **D2 XGBoost missing values: median-imputed by default** (`models.xgboost.missing_values: impute`).
  With XGBoost's native NaN handling, a forward-filled lab that is still NaN means "never
  measured", and trees learn from that. VL would then contain part of M, and V would contain vital
  measurement information, so the arms would no longer be strictly nested. Imputation fit on the
  training data keeps VM−V, VL−V and VLM−VL clean. `native` is available as a sensitivity analysis.
- **D3 Post-onset hours dropped** (`label.drop_post_onset_hours: true`), so every evaluated hour
  is a pre-onset hour and AUROC/AUPRC are not inflated by hours when sepsis is already present.
  Positive hours are the 6 h before onset (the Challenge label).
- **D4 Variables not used as inputs:** Unit1/Unit2 (ICU type; a likely site fingerprint; their
  missing rates are in the audit), HospAdmTime (reflects each hospital's admission workflow) and
  ICULOS (time in the ICU; Jin and Lee, Appl. Sci. 2026, also removed it to limit temporal
  leakage). Measurement counts still grow with time in the ICU; this is part of what the M
  features encode.
- **D5 Internal thresholds** are chosen on the same out-of-fold predictions they are evaluated on,
  so internal sensitivity is ≈ 0.80 by construction; internal specificity, PPV and alert burden
  are the reference values. Transfer thresholds come from the other hospital.
- **D6 Alert counting:** every evaluated hour at or above the threshold counts as one alert (no
  suppression window). A patient is a false-alarm patient if any of their hours alerts.
- **D7 Calibration of LR:** the paper run uses unweighted LR (`models.logreg.class_weight: null`),
  so its predicted risks can be read as probabilities. `balanced` is available but inflates risks.
- **D8 Hyperparameters for internal CV** are tuned on the same hospital (not nested), which can make
  internal results slightly optimistic. Transfer results use source-only tuning.
- **D9 Bootstrap details:** thresholds are held fixed within the bootstrap; calibration slope and
  calibration-in-the-large are refitted in each resample with 2 Newton steps from the full-sample
  estimate; median lead time is the weighted lower median.
- **D10** Septic patients labelled from their very first hour have an uncertain onset; their number
  is reported in the audit. They are kept.

## 6. Data and citation

PhysioNet/Computing in Cardiology Challenge 2019, https://physionet.org/content/challenge-2019/1.0.0/
(see that page for the licence and required citations). Cite Reyna et al., _Crit Care Med_
2020;48(2):210–217, doi:10.1097/CCM.0000000000004145, and Goldberger et al., _Circulation_
2000;101(23):e215–e220.

## 7. Repository layout

```
config.yaml          seeds, paths, hyperparameters, design switches
run_all.py           one command, end to end
src/data.py          loading, labels, audit
src/features.py      leakage-free hourly features and the nine arms
src/models.py        patient-grouped CV, XGBoost tuning, full-source fits
src/evaluate.py      metrics, thresholds, paired patient-level bootstrap
src/plots.py         vector-PDF figures (grayscale-safe, 8 pt at 3.5 in)
tests/               unit tests and the synthetic-data generator (testing only)
colab_run.ipynb      Colab notebook with the steps above
notebooks/           Kaggle notebook of the paper run (v6)
results/, figures/   outputs of the paper run
```

## Review round 3: time-in-ICU control arm and seed check

`control_eval.py` fits a control arm VT (vital signs plus hours since ICU admission) exactly like the main arms and
evaluates it on the same patient bootstrap draws as `run_all.py`, so contrasts with the cached V, VMc and VM
predictions are paired. It also refits V, VL, VM and VMf with two further seeds. Outputs:
`results/control_results.csv`, `control_differences.csv`, `control_check.csv` (cached arms reproduce
`main_results.csv`), `control_xgb_tuning.csv`, `control_run_info.json`, `seed_check.csv`, `control_log.txt`.

    python control_eval.py --cache-dir data/cache --pred-file data/cache/predictions.npz

## Review round 4: nested time-in-ICU arms

`control2_eval.py` adds hours since ICU admission to VMc, VM and VL (arms VTc, VTM, VTL), so that what counts, the
M block and laboratory values add once time is in the model can be measured directly (VTc - VT, VTM - VT,
VTL - VT). It reuses the VT predictions of `control_eval.py` and the same bootstrap draws. Outputs:
`results/control2_results.csv`, `control2_differences.csv`, `control2_check.csv`, `control2_xgb_tuning.csv`,
`control2_run_info.json`.

    python control2_eval.py --cache-dir data/cache --pred-file data/cache/predictions.npz \
        --vt-file results/predictions_control.npz
