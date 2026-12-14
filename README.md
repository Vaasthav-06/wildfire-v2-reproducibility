# Wildfire V2 reproducibility package

## Start here: the corrected India-masked V2 experiment

The current paper and all current results come from the **corrected India-masked V2 experiment**:

| Item | Value |
|---|---|
| Domain | Buffered mainland India: 0.25° ERA5 cells whose centre lies within 0.25° of the Natural Earth 1:10 m mainland-India polygon, permanent-water cells removed. 4,744 eligible cells (4,741 hold rows) |
| Data | 1,833,154 cell-day rows, exactly 1:1 (916,577 fire / 916,577 control), 2018-02-01 to 2025-12-31, 2,851 dates |
| Features | 9: month_sin, month_cos, temp, humidity, wind, vpd, vpd_wind, evi, elevation_m |
| Test period | 2024-01-01 to 2025-12-31, 501,062 rows. Not used for fitting, calibration or thresholds, but already scored in an earlier box-domain version |
| Headline | Forward Stack test ROC-AUC 0.8403 [0.8206, 0.8570] |
| Current paper | `v2c4_Research_paper_v2_revised.pdf` in release **v2.4.0** |

No model has been retrained since v2.0.0. Releases v2.1.0 to v2.4.0 add checks, corrected text and Kukrail screening outputs only.

## Which release holds what

Releases v2.0.0 to v2.4.0 belong to the current experiment. Each release has a `RELEASE_ASSETS_*.json` file with SHA-256 hashes.

| Release asset | Put it here (repository root = `.`) |
|---|---|
| v2.4.0 `v2c4_source_code_update.zip` | extract at `.` (adds `experiments/`, `src/v2_india/`, `requirements_v2c.txt`) |
| v2.4.0 `v2c4_reporting_checks.zip` | extract at `.` (adds `experiments/v2_india_corrected/artifacts/dec14_checks/`) |
| v2.4.0 `v2c4_kukrail_study_area_results.zip` | extract into `experiments/v2_india_corrected/artifacts/` (gives `stage2_matched/`) |
| v2.4.0 `v2c4_manuscript_sources.zip` | extract into `Research Paper Draft/manuscript/revised/` |
| v2.0.0 `v2c_results_tables_stats_figures_logs.zip` | extract into `experiments/v2_india_corrected/artifacts/` (gives `results/`, `manifests/`, `logs/`, `forks/`) |
| v2.0.0 `v2c_test_predictions_all_models.parquet` | `experiments/v2_india_corrected/artifacts/results/test_predictions_all_models.parquet` |
| v2.0.0 `v2c_dataset_v2.parquet` | `experiments/v2_india_corrected/artifacts/data/dataset_v2.parquet` |
| v2.0.0 `v2c_model_*.pkl` | `experiments/v2_india_corrected/artifacts/models/<name>.pkl` (drop the `v2c_model_` prefix) |
| v2.0.0 other `v2c_*.parquet` | `experiments/v2_india_corrected/artifacts/results/` or `.../data/` (same name without the `v2c_` prefix) |
| v2.1.0 `v2c1_supplementary_checks.zip` | extract into `experiments/v2_india_corrected/artifacts/results/` (gives `supplementary_checks/`) |

Older PDFs and source zips in v2.0.0 to v2.3.0 are superseded by v2.4.0.

## Set up and check the results (exact commands)

The base code is commit `942c0ec` of this repository; later commits on `main` change only this README. The v2.4.0 source zip is an overlay: it only adds the current experiment's scripts and configs, so apply it on top of the base code.

```bash
git clone https://github.com/Vaasthav-06/wildfire-v2-reproducibility.git
cd wildfire-v2-reproducibility
gh release download v2.4.0 -p "v2c4_source_code_update.zip" -p "v2c4_reporting_checks.zip" -p "RELEASE_ASSETS_v2.4.0.json"
gh release download v2.0.0 -p "v2c_results_tables_stats_figures_logs.zip" -p "v2c_test_predictions_all_models.parquet" -p "RELEASE_ASSETS_v2.0.0.json"
gh release download v2.1.0 -p "v2c1_supplementary_checks.zip"
# verify every file against the SHA-256 values in the RELEASE_ASSETS_*.json files before use
python -m zipfile -e v2c4_source_code_update.zip .
python -m zipfile -e v2c4_reporting_checks.zip .
python -m zipfile -e v2c_results_tables_stats_figures_logs.zip experiments/v2_india_corrected/artifacts
python -m zipfile -e v2c1_supplementary_checks.zip experiments/v2_india_corrected/artifacts/results
mv v2c_test_predictions_all_models.parquet experiments/v2_india_corrected/artifacts/results/test_predictions_all_models.parquet
python -m venv venv && . venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements_v2c.txt                # Python 3.12
```

Run from the repository root, always with `-m`:

```bash
# 1. exactness of the bootstrap code against scikit-learn on the saved Forward Stack scores
python -B -m experiments.v2_india_corrected.scripts.p4_statistics --selftest
# 2. per-model metrics with 2,000-replicate monthly block-bootstrap intervals (writes results/stats/*.csv)
python -B -m experiments.v2_india_corrected.scripts.p4_statistics --section models
```

Expected values (`results/stats/model_metrics_ci.csv` and `weighted_metrics_ci.csv`, Forward Stack):

| Check | Expected |
|---|---|
| Self-test | max difference vs scikit-learn below 1e-9 |
| Test ROC-AUC [95% CI] | 0.8403 [0.8206, 0.8570] |
| Average precision | 0.8208 |
| Brier score | 0.1627 |
| Precision / recall / FPR at threshold 0.3821 | 0.6928 / 0.8824 / 0.3912 |
| Weighted ROC-AUC [95% CI] | 0.8446 [0.8281, 0.8571] |
| Weighted average precision [95% CI] | 0.4303 [0.3172, 0.5207] |
| Weighted frame (test period) | 710 dates, 250,531 fire + 2,325,339 represented control cell-days = 2,575,870; 9.73% fire |

The weighted frame contains the retained positives and every eligible, neighbour-excluded control cell of the retained dates. It is not a natural fire prevalence.

Further checks:

- `experiments.v2_india_corrected.scripts.p8_dec14_checks` recomputes the weighted frame, the buffered-domain counts, the MODIS quality-code counts and the patch-outline validity. It also needs `v2c_dataset_v2.parquet` (as above) and `v2c4_kukrail_study_area_results.zip`. The SRTM raster is not redistributed, so its archived metadata record is used.
- `p4_statistics` without `--section` recomputes every statistics table. It needs all v2.0.0 prediction files and `v2c_reserve_era5_cells.parquet` in `artifacts/data/`.
- To rebuild the paper, run `experiments.v2_india_corrected.scripts.p5_report_assets`, then `latexmk -pdf Research_paper_v2_revised_formatted.tex` in `Research Paper Draft/manuscript/revised/`.

Not included: raw provider archives (NASA FIRMS, ECMWF ERA5, NASA MODIS, SRTM, ESA WorldCover). Rebuilding the features or refitting the models needs those products and is not required for any check above. The Kukrail Earth Engine export scripts need your own Earth Engine project.

## Archive: older experiments (not comparable with the current results)

* **Legacy box-domain V2 (release v1.0.0).** 1,870,690-row date-balanced dataset, nine-feature Forward Stack, 510,308-row test. Its control domain was a latitude-longitude box, and 64.4% of its controls lay outside the India domain. Use only as a historical baseline. Its manuscript ([TeX](Research%20Paper%20Draft/manuscript/Research_paper_v2_rebuilt.tex), [PDF](Research%20Paper%20Draft/manuscript/Research_paper_v2_rebuilt.pdf)), [audit](Research%20Paper%20Draft/manuscript/EVIDENCE_AUDIT.md) and the scripts `scripts/audit_v2_*.py` and `scripts/audit_optical_export.py` refer to that version. `RELEASE_ASSETS.json` lists the v1.0.0 assets.
* **India-masked V5 replication (release v1.0.0).** A different 4,694-cell domain, ecological 1:3 sampling, 36 features and a standalone XGBoost. Its results are not paired replacements for V2 results.
* The `supplementary/optical` outputs in this commit come from the earlier Kukrail exports. The current Kukrail screening (full 1,380.41 ha study outline, common May-August window) is in v2.4.0.
