# Satellite-detected fire activity in India: data, code, and saved results

Data and code for the article *Classifying Satellite-Detected Fire Activity in India: Effects of Sampling, Time, and Region*.

**Everything is in one release: [v3.0.0](https://github.com/Vaasthav-06/wildfire-v2-reproducibility/releases/tag/v3.0.0).** Older releases are kept only as an archive.

| Item | Value |
|---|---|
| Study area | Buffered mainland India: 0.25° cells whose center lies within 0.25° of the Natural Earth 1:10m outline, without permanent water; 4,744 cells |
| Data | 1,833,154 rows (one cell on one day), exactly one control for each fire cell-day, February 1, 2018, to December 31, 2025, 2,851 dates |
| Predictors | 9: temperature, relative humidity, wind speed, vapor pressure deficit (VPD), VPD × wind speed, vegetation index (EVI), elevation, sine and cosine of the month |
| Test rows | 501,062 rows of 2024 and 2025. They were never used to fit, calibrate, or set thresholds, but models with another control area had been scored on these years before |
| Main result | Forward Stack, AUC 0.8403 (95% interval 0.8206 to 0.8570) |

## What is in the release

Extract every ZIP in the same empty folder. All files then have the right place; nothing has to be renamed.

| File | Content |
|---|---|
| `v3_code.zip` | All analysis scripts, shared modules, settings, study-area outline |
| `v3_results.zip` | Statistics tables, thresholds, date-by-date sampling record, calibration bins, checks, Kukrail results |
| `v3_predictions.zip` | Row-level predictions of all experiments, split assignments, training row identifiers of the region experiment, fire types |
| `v3_data.zip` | Data set, random-uniform controls, grid |
| `v3_models.zip` | The eight fitted models of the model comparison, 509 MB |
| `v3_kukrail.zip` | Kukrail screening: yearly composites, screening layers, and scene lists for the seasons ending on August 31 and on June 30 |
| `v3_CHECKSUMS.sha256` | SHA-256 of every single file inside the ZIP files |
| `RELEASE_ASSETS_v3.0.0.json` | SHA-256 of the ZIP files |

Where to find the main records, all below `experiments/v2_india_corrected/artifacts/`:

| Record | File |
|---|---|
| Data set | `data/dataset_v2.parquet` |
| Date-by-date sampling record | `results/supplementary_checks/sampling_ledger.csv` |
| Split assignments | `results/split_row_ids.parquet` |
| Predictions of all models on the test rows | `results/test_predictions_all_models.parquet` |
| Thresholds | `results/thresholds_all_models.json` |
| Statistics with 95% intervals | `results/stats/` |
| Check of fire types | `results/fire_type_check/` |
| Models with controls from the latitude-longitude box | `results/diagnostic_domain_effect.json`; the table is in `results/v2/tables/` at the top level |

## Check the results

Needs Python 3.12 and three files: code, results, and predictions.

```bash
mkdir india-fire && cd india-fire
gh release download v3.0.0 -R Vaasthav-06/wildfire-v2-reproducibility -p "v3_code.zip" -p "v3_results.zip" -p "v3_predictions.zip" -p "v3_CHECKSUMS.sha256"
for f in v3_code v3_results v3_predictions; do python -m zipfile -e $f.zip .; done
python -m venv venv && . venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements_v2c.txt
```

Run from this folder, always with `-m`:

| Command | What it does |
|---|---|
| `python -B -m experiments.v2_india_corrected.scripts.quick_check` | Calculates the main results again from the saved predictions and compares them with the saved tables (about half a minute) |
| `python -B -m experiments.v2_india_corrected.scripts.p4_statistics --selftest` | Compares the bootstrap code with scikit-learn |
| `python -B -m experiments.v2_india_corrected.scripts.p4_statistics` | Calculates all statistics tables with 2,000 bootstrap replicates (about 20 minutes; also needs `v3_data.zip`) |
| `python -B -m experiments.v2_india_corrected.scripts.p14_article_figures 3 4 5 6` | Draws Figures 3 to 6 again; without numbers it draws all figures (also needs `v3_data.zip` and `v3_kukrail.zip`) |
| `python -B -m experiments.optical_stage2.scripts.p8_season_same_support` | Repeats the Kukrail screening with both season ends (also needs `v3_kukrail.zip`) |

The figures are written to `Research Paper Draft/manuscript/article/figures/`.

Expected values:

| Check | Value |
|---|---|
| Forward Stack: AUC, average precision, Brier score | 0.8403, 0.8208, 0.1627 |
| Forward Stack at threshold 0.3821: precision, recall, false-positive rate | 0.6928, 0.8824, 0.3912 |
| Forward Stack, controls weighted to all eligible controls: AUC, average precision | 0.8446, 0.4303 |
| Same-date (DCNS) and random (RU) controls, all test months: AUC | 0.8349, 0.7993 |
| The same in July to September: AUC | 0.8167, 0.8346 |
| Regions left out of training: change in AUC | -0.188 to -0.064 |
| Kukrail, season to August 31 and to June 30: flagged area | 55.51 ha, 48.92 ha |

## Use a fitted model

Python pickle files can run code. Load them only if the checksums agree. This example needs `v3_code.zip`, `v3_data.zip`, and `v3_models.zip`:

```python
import joblib
import pandas as pd

A = "experiments/v2_india_corrected/artifacts/"
columns = ["month_sin", "month_cos", "temp", "humidity", "wind", "vpd", "evi", "vpd_wind", "elevation_m"]  # keep this order
rows = pd.read_parquet(A + "data/dataset_v2.parquet", filters=[("acq_date", ">=", pd.Timestamp("2025-12-20"))])
saved = joblib.load(A + "models/all_models/Forward_Stack.pkl")
score = saved["calibrator"].predict(saved["estimator"].predict_proba(rows[columns])[:, 1])
alarm = score >= saved["thr_balanced"]
```

The scores refer to a sample with one control for each fire cell-day. They are not daily probabilities of fire. The Web-14 side model needs 14 other inputs; `build_web14_features` in `src/features/shared_features.py` makes them from the same rows.

## Names in the code

| In the code | In the article |
|---|---|
| LOZO, zone | Region-transfer experiment, regional rectangle |
| temporal baseline | All-India reference model |
| positive, negative | Fire cell-day, control |
| Stage 2 | Optical screening at Kukrail |
| v2_india_corrected | The experiment of the article |

## What is not included

- **Source data.** VIIRS detections (NASA FIRMS), ERA5 (ECMWF), MODIS EVI (NASA), and WorldCover (ESA) are public. They are needed only to build the data set or fit the models again (`p2_build_dataset`, `p3_train_eval`, `p13_fire_type_check`). `p5_report_assets`, which wrote the saved numbers, also needs files of the older releases.
- **Elevation raster.** Its original source was not recorded. Its checksum and grid are in `dec16_checks/srtm_provenance.json`.
- **Some fitted models.** The models of the control-sampling, region, and predictor-group experiments were not saved; their row-level predictions are here. For the two models trained only on 2022, only the summary table is available.
- The Earth Engine scripts need your own project name in `PROJECT`.

Paths in the JSON records are given relative to the repository root.

## Archive

Releases v2.0.0 to v2.5.3 hold the same data set, models, and predictions in single files. Release v1.0.0 and the files in this branch belong to older experiments with another control area or another data set. Their results cannot be compared with the values above.
