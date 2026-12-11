# Evidence audit of Research_paper_v2(4)

Updated: 11 December 2026. This review is about the 13-page V2 PDF in this folder. The nearby `Research_paper_v2.tex` now describes a different V5 experiment and cannot be used as the editable source of this PDF. A concise, editable evidence-checked reconstruction is now available as `Research_paper_v2_rebuilt.tex` and `Research_paper_v2_rebuilt.pdf`. It reports unresolved evidence limits explicitly and is not a claim that an exact V2-method India-clipped model or matched-season optical study has been completed.

## Step 1 - Records found

| Record | Local evidence | Status |
|---|---|---|
| Code/configuration | `scripts/build_dataset_v2.py`, `scripts/train_and_eval_v2.py`, `configs/pipeline_v2.yaml` | Present |
| Dataset and split | `data/v2/dataset_v2.parquet`, `results/v2/tables/fit_lineage.csv`, `results/v2/date_by_label_counts.csv`, newly exported `audit_outputs/v2_split_row_ids.parquet` | Present; row-level split assignments exported |
| Models | `models/v2/forward_stack_v2.pkl`, `xgboost_v2.pkl`, `production_model.pkl` | Present |
| Predictions/evaluation | `results/v2/test_predictions_v2.parquet`, `results/v2/tables/`, `run_manifest.json` | Main test predictions present; row-level ablation/LOZO predictions absent |
| Sampling | `data/v2/ru_train_controls_v2.parquet`, dataset inclusion probabilities and weights | Present; full per-date eligible candidate pool not exported |
| Geography/optical | `WILDFIRE_WEB/data/india.geojson`, reserve boundaries, Kukrail 2021-2026 index rasters, local NDVI-change raster, grids and candidate patch shapefiles | Partial; original Stage 2 AOI, scene/QA masks, retained-pixel masks, and May-Aug-only 2021-2025 composites absent |

The curated public code and documentation repository is [wildfire-v2-reproducibility](https://github.com/Vaasthav-06/wildfire-v2-reproducibility). Processed datasets, saved models, and row-level V5 experiment predictions are attached to its [v1.0.0 release](https://github.com/Vaasthav-06/wildfire-v2-reproducibility/releases/tag/v1.0.0), with SHA-256 hashes in `RELEASE_ASSETS.json`. V2 and V5 are labelled as different experiments.

## Step 2 - Sampling, dates, and India boundary

Re-reading `data/v2/dataset_v2.parquet` gives **1,870,690 rows: 935,345 positive and 935,345 negative**. The 2024-2025 test file has **510,308 rows: 255,154 each**. All 2,852 represented dates are balanced. From 1 February 2018 to 31 December 2025 there are 2,891 calendar dates, leaving **39 absent**. The new `supplementary/missing_39_date_evidence.csv` explains every date: **34** are listed in [NASA FIRMS missing-data records](https://firms.modaps.eosdis.nasa.gov/api/missing_data/); **three** more fall inside [NASA MODAPS Suomi-NPP outage intervals](https://modaps.modaps.eosdis.nasa.gov/services/production/outages_suomi_npp.html); and **two** have only detections below the paper's 1 MW filter. The three local raw archives have zero detections on the 37 outage dates. These records document missing data, but do not quantify India-specific coverage on surrounding dates.

The V2 sampling domain is **a bounding box with three hand-written ocean exclusions**, not a true India polygon. Prior spatial audit found **602,783 of 935,345 control rows outside a buffered mainland India polygon**, plus 5,476 water controls. This is a material flaw: the 0.9132 test AUC measures separation against many geographically easy controls. For an independently reproducible India study, freeze a versioned India polygon, specify coast/island and water rules, publish its hash, re-sample eligible controls within it for every date, and retrain/retest. The existing V2 performance numbers must remain labeled as the legacy box-domain benchmark. A later V5 cleaned dataset exists, but its model, features, and test cohort differ and its results cannot replace V2 numbers silently.

## Step 3 - Training and leakage records

| Stage | Dates | Rows | Purpose |
|---|---|---:|---|
| Train | 2018-02-01 to 2022-12-31 | 1,111,276 | Base learners and forward-stack folds |
| Validation | 2023-01-01 to 2023-09-30 | 193,792 | Principal model selection |
| Calibration | 2023-10-01 to 2023-12-31 | 55,314 | Isotonic mapping and thresholds |
| Test | 2024-01-01 to 2025-12-31 | 510,308 | Final scores |

Forward-stack out-of-fold blocks are recorded in `results/v2/forward_folds.json`. The selected balanced threshold is **0.44186** and the high-precision threshold **0.72318**. The sampling DCNS/RU comparison and LOZO use separate fits in `scripts/train_and_eval_v2.py`; their outputs use threshold **0.5**. Both side experiments fit on **all 2018-2023 rows, including the main protocol's validation and calibration dates**. They do not use 2024-2025 test rows for fitting, but they are not independent repetitions of the main Train/Validation/Calibration protocol. Label these as separate retrospective designs. The V2 records do not establish absence of all geographic leakage; the box-domain contamination above is proven.

## Step 4 - Table V and Figure 8

The ablation CSV proves that every delta in Table V uses **XGBoost nine-feature AUC 0.91107** as reference, not Forward Stack 0.91324. Table V's four rows agree with this XGBoost reference to displayed precision. The Fig. 8 axis text saying “principal 9-feature model” is ambiguous and should say “XGBoost 9-feature reference (AUC 0.91107).” A corrected, readable Figure 8 is in `audit_outputs/corrected_figure8.pdf`; the exact table is `audit_outputs/ablation_corrected.csv`. Raw and calibrated Forward Stack test AUCs are **0.913313** and **0.913237** respectively; these are different score types and must not be interchanged. At the balanced thresholds, **Logistic Regression has highest recall (95.13%)**, versus Forward Stack **91.77%**. The selected Forward Stack has the best F1 among the six nine-feature candidates, **0.84647**. Do not call it the highest-recall model.

## Step 5 - Evaluation

From the saved Forward Stack test predictions at threshold 0.44186: **TP 234,159; FP 63,945; FN 20,995; TN 191,209**. Precision **78.55%**, recall **91.77%**, and false-positive rate **25.06%**. A new **2,000-replicate monthly block bootstrap** of calibrated AUC (seed 42) gives a 95% percentile interval **0.90224 to 0.92202**. This resampling is reproducible from `scripts/audit_v2_metrics.py` and `audit_outputs/bootstrap_auc_2000.npy`. It is not numerically identical to the old 100-replicate interval, and the manuscript must state the chosen block definition. The ten uniform calibration bins, including counts and observed positives, are exported in `audit_outputs/calibration_bins_with_counts.csv`.

For Kukrail's **115** Stage 1 test records, the saved reserve evaluation gives **TP 72, FP 30, FN 6, TN 7**. Precision **70.59%**, recall **92.31%**, FPR **81.08%**. That FPR is critical context for the apparently high recall. The published reserve row can be checked against `results/v2/tables/reserve_stage1_test_metrics.csv`; row-level reserve assignments were not exported as a separate file.

## Step 6 - Optical Stage 2

The yearly Kukrail index rasters and exported grids/patches exist. From retained exports, `scripts/audit_optical_export.py` now produces an observed-footprint mask, two NDVI-decline masks, a dated-candidate mask, GeoJSON monitoring grids, retained candidate patches, and a measured-area ledger in `supplementary/optical/`. It independently reproduces 5,969 observed pixels (59.69 ha), 1,526 declining pixels (15.26 ha), 722 dated pixels (7.22 ha), 4.0506 ha of pre-pruning grid flags, 15 retained patches (1.3835 ha), and Top-10 grid area 1.9155 ha. Only 63 of 78 monitoring-grid centres fall within the regional boundary. **These are derived legacy masks, not the original processing masks or screening AOI.** A further search of the separate `UAV_4_Case_Studies` workspace found no Kukrail AOI or source masks. The original scene list, cloud/QA masks, common May-Aug 2021-2025 composites, and exact screening AOI remain missing. The current 2021-2025 composites cover May-September while 2026 covers May-August. Therefore a fair six-year May-Aug comparison and a full original-AOI area verification **cannot be reconstructed from the retained annual composites**. Retain Stage 2 only as a **supplementary exploratory screening case**. The corrected Figure 12c axis says **“Candidate disturbed area (ha)”**; “encroachment” is not verified.

## Step 7 - Manuscript and references

The original PDF has 13 pages and is readable as a draft, but it is **not a final verified India-only experiment**. Its editable V2 TeX source is missing. The rebuilt four-page manuscript is an evidence-checked rewrite with corrected Table V, Figure 8, a new Figure 12c axis label, and explicit Stage 2 limits. It is shorter than the original and does not replace missing experimental evidence. The bibliography audit resolves **13 DOI entries through Crossref and three dataset DOIs through DataCite**. Nine entries have no DOI in this bibliography; their titles were checked against publisher, provider, archive, or library records, including the Xu et al. arXiv record. The public repository and release links are given above.

## Reproduction files created in this review

- `scripts/audit_v2_metrics.py` and `scripts/audit_v2_figure8.py`
- `audit_outputs/verified_metrics.json`, `missing_dates.csv`, `calibration_bins_with_counts.csv`, `ablation_corrected.csv`, `bootstrap_auc_2000.npy`, `corrected_figure8.pdf`

**Recommended submission path:** preserve this V2 PDF as a historical draft; obtain its original TeX or Word source, rebuild the India-masked dataset and models, recover the Stage 2 AOI and scene-level assets, then prepare and inspect a new final PDF. Do not relabel the later V5/V6 paper as a corrected V2 experiment.
