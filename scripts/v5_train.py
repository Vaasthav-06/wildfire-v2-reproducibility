"""Single reproducible Research V5 model training CLI entry point (`P06`, `P07`).

Usage:
    # Pre-training dry-run verification (NO .fit(), NO model training):
    .\\venv\\Scripts\\python.exe -B -m scripts.v5_train --dry-run

    # Authorized single final training run:
    .\\venv\\Scripts\\python.exe -B -m scripts.v5_train --config-dir research_v5/configs
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from src.v5.contract import KEY_COLS, TARGET_COL
from src.v5.features_v5 import (
    DEFAULT_CELL_STATIC_PATH,
    DEFAULT_FEATURE_CUBE_PATH,
    get_feature_names,
    materialize_features,
)
from src.v5.model_v5 import (
    DEFAULT_SPLIT_MANIFEST_PATH,
    compute_sha256,
    compute_total_weights,
    detect_gpu_support,
    load_model_config,
    load_train_and_val_keys,
    run_training_dry_run,
    train_v5_model,
)
from src.v5.sampling_v5 import DEFAULT_SAMPLE_WEIGHTS_PATH, DEFAULT_SAMPLING_TRAIN_PATH
from src.v5.spatial_v5 import DEFAULT_CELL_ZONE_MAP_PATH, DEFAULT_REGIONAL_WEIGHT_TABLE_PATH


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research V5 single reproducible training entry point (XGBoost GPU Hist)."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("research_v5/configs"),
        help="Directory containing frozen V5 YAML configs (default: research_v5/configs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify RAM/VRAM, GPU, SHA-256 hashes, materialized float32 features, and w_total WITHOUT fitting.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest UBJSON checkpoint in checkpoint_dir if present.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU tree_method='hist' instead of CUDA GPU.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_dir = Path(args.config_dir)
    model_cfg_path = config_dir / "model.yaml"
    features_cfg_path = config_dir / "features.yaml"
    sampling_cfg_path = config_dir / "sampling.yaml"

    cfg = load_model_config(model_cfg_path)

    if args.dry_run:
        summary = run_training_dry_run(cfg, config_dir=config_dir)
        print(json.dumps(summary, indent=2))
        if not summary["memory_check"]["within_rss_budget"] or not summary["memory_check"]["within_vram_budget"]:
            print("WARNING: Estimated memory exceeds configured budget.", file=sys.stderr)
            return 1
        return 0

    split_manifest_p = Path((cfg.get("input_paths") or {}).get("split_manifest", DEFAULT_SPLIT_MANIFEST_PATH))
    feature_names = get_feature_names(features_cfg_path)
    inputs = cfg.get("input_paths") or {}

    cube_p = Path(inputs.get("feature_cube", DEFAULT_FEATURE_CUBE_PATH))
    static_p = Path(inputs.get("cell_static", DEFAULT_CELL_STATIC_PATH))
    zone_map_p = Path(inputs.get("cell_zone_map", DEFAULT_CELL_ZONE_MAP_PATH))
    weight_tbl_p = Path(inputs.get("regional_weight_table", DEFAULT_REGIONAL_WEIGHT_TABLE_PATH))
    train_keys_p = Path(inputs.get("train_keys", DEFAULT_SAMPLING_TRAIN_PATH))
    sample_weights_p = Path(inputs.get("sample_weights", DEFAULT_SAMPLE_WEIGHTS_PATH))

    train_keys, val_keys, manifest = load_train_and_val_keys(cfg, split_manifest_path=split_manifest_p)

    X_train = materialize_features(
        train_keys[list(KEY_COLS)],
        config_path=features_cfg_path,
        cube_path=cube_p,
        static_path=static_p,
        feature_names=feature_names,
    )
    X_val = materialize_features(
        val_keys[list(KEY_COLS)],
        config_path=features_cfg_path,
        cube_path=cube_p,
        static_path=static_p,
        feature_names=feature_names,
    )

    if not np.isfinite(X_train.to_numpy(dtype=np.float32, copy=False)).all():
        raise ValueError("Non-finite values detected in materialized train features")
    if not np.isfinite(X_val.to_numpy(dtype=np.float32, copy=False)).all():
        raise ValueError("Non-finite values detected in materialized val features")

    w_train = compute_total_weights(
        train_keys,
        train_keys["w_sampling"],
        zone_map=zone_map_p,
        weight_table=weight_tbl_p,
    )
    w_val = np.asarray(val_keys["w_sampling"], dtype=np.float32)
    if not np.isfinite(w_val).all() or (w_val <= 0.0).any():
        raise ValueError("Invalid non-positive or non-finite val weights")

    y_train = train_keys[TARGET_COL].to_numpy(dtype=np.float32)
    y_val = val_keys[TARGET_COL].to_numpy(dtype=np.float32)

    del train_keys, val_keys
    gc.collect()

    gpu_info = detect_gpu_support()
    use_gpu = (not args.cpu) and bool(gpu_info["cuda_ready"])

    metadata_extra = {
        "zero_date_overlap": bool(manifest.get("zero_date_overlap", False)),
        "weighting_policy": dict(cfg.get("weighting_policy") or {}),
        "config_hashes": {
            "model_yaml": compute_sha256(model_cfg_path),
            "features_yaml": compute_sha256(features_cfg_path),
            "sampling_yaml": compute_sha256(sampling_cfg_path),
            "split_manifest_json": compute_sha256(split_manifest_p),
        },
        "dataset_hashes": {
            "sampling_v5_train": compute_sha256(train_keys_p),
            "sample_weights_v5": compute_sha256(sample_weights_p),
            "feature_cube_v5": compute_sha256(cube_p),
            "cell_static_v5": compute_sha256(static_p),
            "cell_zone_map_v5": compute_sha256(zone_map_p),
            "regional_weight_table_v5": compute_sha256(weight_tbl_p),
        },
    }

    result = train_v5_model(
        cfg=cfg,
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_val=X_val,
        y_val=y_val,
        w_val=w_val,
        feature_names=feature_names,
        resume=bool(args.resume),
        use_gpu=use_gpu,
        metadata_extra=metadata_extra,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
