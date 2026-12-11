"""CLI script to build V5 environmental feature caches, run Train-only audit, and materialize features_v5.parquet.

Usage:
  1. Build compact caches + run Train-split-only redundancy audit:
     python -m scripts.v5_build_features --audit-only
  2. Materialize features_v5.parquet using frozen research_v5/configs/features.yaml:
     python -m scripts.v5_build_features --skip-caches
  3. Full build + audit + materialize:
     python -m scripts.v5_build_features
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.v5.contract import KEY_COLS, SPLIT_BOUNDARIES, assign_split
from src.v5.features_v5 import (
    CANDIDATE_FEATURE_COLS,
    DEFAULT_CELL_STATIC_PATH,
    DEFAULT_DATASET_V5_CLEAN_PATH,
    DEFAULT_FEATURE_CUBE_PATH,
    DEFAULT_FEATURES_CONFIG_PATH,
    DEFAULT_FEATURES_PARQUET_PATH,
    audit_features_on_train,
    build_cell_static_v5,
    build_feature_cube_v5,
    get_eligible_feature_mask,
    get_feature_names,
    materialize_features,
)


def _get_peak_rss_mb() -> float:
    """Return process PeakWorkingSetSize in MB on Windows (0.0 fallback on non-Windows)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-caches", action="store_true", help="Reuse existing cell_static_v5 & feature_cube_v5")
    parser.add_argument("--audit-only", action="store_true", help="Run Train-only audit on candidate features without writing features_v5.parquet")
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional path to save Train-only audit JSON")
    parser.add_argument("--config", type=Path, default=DEFAULT_FEATURES_CONFIG_PATH)
    parser.add_argument("--cube-path", type=Path, default=DEFAULT_FEATURE_CUBE_PATH)
    parser.add_argument("--static-path", type=Path, default=DEFAULT_CELL_STATIC_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_V5_CLEAN_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_FEATURES_PARQUET_PATH)
    args = parser.parse_args()

    t0 = time.time()

    if not args.skip_caches:
        print("[M2] Building data/v5/cell_static_v5.parquet (windowed SRTM + WorldCover 2021)...")
        static_df = build_cell_static_v5(out_path=args.static_path)
        print(
            f"[M2] cell_static_v5 ready: {len(static_df):,} cells, "
            f"elevation finite={(np.isfinite(static_df['elevation_m']).sum())}/{len(static_df)}, "
            f"peak_rss={_get_peak_rss_mb()} MB"
        )

        print("[M2] Building data/v5/feature_cube_v5.npz (year-by-year ERA5 + EVI + causal fire history)...")
        build_feature_cube_v5(
            static_df=static_df,
            static_path=args.static_path,
            dataset_v5_clean_path=args.dataset_path,
            out_path=args.cube_path,
        )
        cube_mb = round(args.cube_path.stat().st_size / (1024.0 * 1024.0), 2)
        print(f"[M2] feature_cube_v5.npz saved ({cube_mb} MB), peak_rss={_get_peak_rss_mb()} MB")
        del static_df
        gc.collect()

    # Load keys ONLY from dataset_v5_clean.parquet (never read labels or test feature distributions)
    keys_df = pd.read_parquet(args.dataset_path, columns=list(KEY_COLS))
    keys_df["acq_date"] = pd.to_datetime(keys_df["acq_date"]).dt.normalize()
    splits = assign_split(keys_df["acq_date"])

    elig_mask = get_eligible_feature_mask(
        keys_df, dates=keys_df["acq_date"], cube_path=args.cube_path, static_path=args.static_path
    )
    print(
        f"[M2] Eligibility across dataset_v5_clean: {int(elig_mask.sum()):,} / {len(keys_df):,} "
        f"({100.0 * elig_mask.mean():.4f}%), ineligible={int((~elig_mask).sum()):,}"
    )

    # Strictly filter to Train split ONLY for missingness, correlation, redundancy & distribution audit
    train_mask = (splits == "train").to_numpy()
    train_elig_mask = train_mask & elig_mask
    train_keys = keys_df.loc[train_elig_mask].reset_index(drop=True)

    # Audit candidate pool if --audit-only or config doesn't exist yet, else audit frozen feature list
    if args.audit_only or not args.config.exists():
        audit_cols = list(CANDIDATE_FEATURE_COLS)
    else:
        audit_cols = get_feature_names(args.config)

    print(f"[M2] Running Train-only audit on {len(train_keys):,} Train rows and {len(audit_cols)} features...")
    train_feats = materialize_features(
        train_keys,
        cube_path=args.cube_path,
        static_path=args.static_path,
        feature_names=audit_cols,
        include_keys=False,
    )
    audit_res = audit_features_on_train(train_feats, train_keys["acq_date"], audit_cols)
    audit_res["dataset_total_rows"] = int(len(keys_df))
    audit_res["dataset_eligible_rows"] = int(elig_mask.sum())
    audit_res["dataset_ineligible_rows"] = int((~elig_mask).sum())
    audit_res["train_total_rows"] = int(train_mask.sum())
    audit_res["train_eligible_rows"] = int(train_elig_mask.sum())
    audit_res["train_ineligible_rows"] = int((train_mask & (~elig_mask)).sum())
    del train_feats, train_keys
    gc.collect()

    print(f"[M2] High-correlation pairs (|r|>0.90) on Train: {len(audit_res['high_corr_pairs'])}")
    for pair in audit_res["high_corr_pairs"]:
        print(
            f"     {pair['feature_a']} vs {pair['feature_b']}: "
            f"pearson={pair['pearson_r']}, spearman={pair['spearman_rho']}"
        )

    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(json.dumps(audit_res, indent=2), encoding="utf-8")
        print(f"[M2] Saved Train audit JSON to {args.audit_json}")

    if args.audit_only:
        print(f"[M2] --audit-only finished in {round(time.time() - t0, 2)}s, peak_rss={_get_peak_rss_mb()} MB")
        return

    # Materialize frozen principal features for all eligible rows of dataset_v5_clean.parquet
    frozen_cols = get_feature_names(args.config)
    elig_keys = keys_df.loc[elig_mask].reset_index(drop=True)
    print(f"[M2] Materializing {len(frozen_cols)} frozen features for {len(elig_keys):,} eligible rows...")
    out_df = materialize_features(
        elig_keys,
        config_path=args.config,
        cube_path=args.cube_path,
        static_path=args.static_path,
        feature_names=frozen_cols,
        include_keys=True,
    )
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out_path, index=False)
    out_mb = round(args.out_path.stat().st_size / (1024.0 * 1024.0), 2)
    print(
        f"[M2] Saved {args.out_path} ({len(out_df):,} rows x {len(out_df.columns)} cols, {out_mb} MB) "
        f"in {round(time.time() - t0, 2)}s, peak_rss={_get_peak_rss_mb()} MB"
    )


if __name__ == "__main__":
    main()
