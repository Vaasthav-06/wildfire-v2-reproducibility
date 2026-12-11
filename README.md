# Wildfire V2 reproducibility package

This package separates two experiments:

* **Legacy V2:** 1,870,690-row date-balanced dataset, nine-feature Forward Stack, 510,308-row test. Its negative-control domain used a bounding box and includes many controls outside mainland India. Use only as a historical baseline.
* **India-masked V5 replication:** a different 4,694-cell mainland study domain, ecological 1:3 sampling, 36 features, and standalone XGBoost. Its results are **not** paired replacements for V2 results.

The [editable V2 manuscript](Research%20Paper%20Draft/manuscript/Research_paper_v2_rebuilt.tex), [PDF](Research%20Paper%20Draft/manuscript/Research_paper_v2_rebuilt.pdf), and [audit](Research%20Paper%20Draft/manuscript/EVIDENCE_AUDIT.md) describe limitations and corrections. The `supplementary/optical` outputs are reconstructed from retained legacy exports; the original screening AOI and matched May-August source composites were unavailable. They are exploratory screening records, not confirmed encroachment.

Large processed datasets, saved models, and row-level experiment predictions are attached to the GitHub release. `RELEASE_ASSETS.json` gives their SHA-256 checksums. Raw FIRMS/ERA5/MODIS provider archives are not redistributed; obtain them from the original providers. The V5 dataset manifest identifies the approximate India polygon and water-mask rule. The `missing_39_date_evidence.csv` ledger links each absent V2 date to NASA records or the FRP filter.

To reproduce the V2 evidence checks: install the project Python dependencies, place release assets in the paths expected by the scripts or adjust paths, then run `scripts/audit_v2_metrics.py`, `scripts/audit_v2_figure8.py`, `scripts/audit_v2_figure12c.py`, and `scripts/audit_optical_export.py`. Build the PDF from its LaTeX directory with `latexmk -pdf Research_paper_v2_rebuilt.tex`.

No claim is made that the retained files can recreate the original Kukrail May-August 2021-2025 composites. See the audit for remaining validation needs.

## Corrected India-masked V2 experiment (release v2.0.0)

Release `v2.0.0` holds the corrected experiment: the dataset rebuilt on a verified mainland-India polygon, all saved models, row-level predictions, split assignments, statistics tables, the matched May-August 2021-2026 Kukrail optical export, the final manuscript (PDF and sources), the source code, and `RELEASE_ASSETS_v2.0.0.json` with SHA-256 checksums. It is not comparable with the box-domain results in `v1.0.0`.
