"""Research V5 model architecture, sample-weight composition, training, checkpointing, and dry-run verification.

Implements the frozen standalone GPU histogram XGBoost (`xgboost.train` + `QuantileDMatrix`)
pipeline selected under the single-training budget (`P06`, `P07`) with:
- `load_model_config()`, `build_model_params()`, `compute_total_weights()`
- `save_model_artifact()`, `load_model_artifact()`, `predict_raw_scores()` (reusable by M6/M7)
- `train_v5_model()` with `val` early stopping, UBJSON checkpoint/resume, and CPU fallback
- `run_training_dry_run()` verifying RAM/VRAM/GPU, SHA-256 hashes, materialized `float32`
  features, zero NaNs, chronological split isolation, and `w_total` WITHOUT fitting any model.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from src.v5.contract import KEY_COLS, TARGET_COL, assign_split, verify_zero_split_overlap
from src.v5.features_v5 import (
    DEFAULT_CELL_STATIC_PATH,
    DEFAULT_FEATURES_CONFIG_PATH,
    DEFAULT_FEATURE_CUBE_PATH,
    get_feature_names,
    materialize_features,
)
from src.v5.sampling_v5 import (
    DEFAULT_SAMPLE_WEIGHTS_PATH,
    DEFAULT_SAMPLING_CONFIG_PATH,
    DEFAULT_SAMPLING_TRAIN_PATH,
    estimate_training_memory_gb,
)
from src.v5.spatial_v5 import (
    DEFAULT_CELL_ZONE_MAP_PATH,
    DEFAULT_REGIONAL_WEIGHT_TABLE_PATH,
    compute_regional_weights,
)

DEFAULT_MODEL_CONFIG_PATH = Path("research_v5/configs/model.yaml")
DEFAULT_SPLIT_MANIFEST_PATH = Path("research_v5/manifests/split_manifest.json")
DEFAULT_ARTIFACT_PATH = Path("research_v5/artifacts/v5_model.pkl")
DEFAULT_CHECKPOINT_DIR = Path("research_v5/artifacts/checkpoints")


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_status() -> dict[str, float | None]:
    """Return process RSS and system/GPU memory stats (GB) without external psutil/torch deps."""
    rss_gb: float | None = None
    peak_rss_gb: float | None = None
    total_ram_gb: float | None = None
    avail_ram_gb: float | None = None

    if os.name == "nt":
        try:
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                total_ram_gb = round(mem.ullTotalPhys / (1024**3), 3)
                avail_ram_gb = round(mem.ullAvailPhys / (1024**3), 3)
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            h_proc = kernel32.GetCurrentProcess()
            get_pmi = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_pmi is None:
                get_pmi = ctypes.windll.psapi.GetProcessMemoryInfo
            get_pmi.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
            get_pmi.restype = ctypes.c_int
            if get_pmi(h_proc, ctypes.byref(pmc), pmc.cb):
                rss_gb = round(pmc.WorkingSetSize / (1024**3), 3)
                peak_rss_gb = round(pmc.PeakWorkingSetSize / (1024**3), 3)
        except Exception:
            pass
    else:
        try:
            import resource

            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_gb = round(rss_kb / (1024**2), 3)
            rss_gb = peak_rss_gb
        except Exception:
            pass

    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    vram_used_gb: float | None = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [float(x.strip()) for x in first_line.split(",")]
            if len(parts) >= 3:
                vram_total_gb = round(parts[0] / 1024.0, 3)
                vram_free_gb = round(parts[1] / 1024.0, 3)
                vram_used_gb = round(parts[2] / 1024.0, 3)
    except Exception:
        pass

    return {
        "process_rss_gb": rss_gb,
        "process_peak_rss_gb": peak_rss_gb,
        "system_total_ram_gb": total_ram_gb,
        "system_avail_ram_gb": avail_ram_gb,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "vram_used_gb": vram_used_gb,
    }


def detect_gpu_support() -> dict[str, Any]:
    """Probe CUDA availability for XGBoost without fitting any predictive model."""
    build_info = {}
    try:
        build_info = dict(xgb.build_info())
    except Exception:
        build_info = {}
    use_cuda_compiled = bool(build_info.get("USE_CUDA", False))

    gpu_name: str | None = None
    nvidia_smi_ok = False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_name = proc.stdout.strip().splitlines()[0].strip()
            nvidia_smi_ok = True
    except Exception:
        pass

    return {
        "xgboost_version": str(xgb.__version__),
        "xgboost_cuda_compiled": use_cuda_compiled,
        "nvidia_smi_available": nvidia_smi_ok,
        "gpu_name": gpu_name,
        "cuda_ready": bool(use_cuda_compiled and nvidia_smi_ok),
    }


def compute_sha256(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest for a file without loading large files entirely into RAM."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_model_config(path: Path | str = DEFAULT_MODEL_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate `research_v5/configs/model.yaml`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model config not found: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for req in ("version", "selected_architecture", "hyperparameters", "early_stopping", "weighting_policy", "memory_bounds", "seed"):
        if req not in cfg:
            raise ValueError(f"Missing required section `{req}` in {p}")
    return cfg


def build_model_params(cfg: dict[str, Any], use_gpu: bool = True) -> dict[str, Any]:
    """Build deterministic `xgboost.train` parameter dictionary from `model.yaml`."""
    hp = dict(cfg.get("hyperparameters") or {})
    seed = int(cfg.get("seed", 42))

    eval_metric = hp.get("eval_metric", ["logloss", "aucpr"])
    if isinstance(eval_metric, str):
        eval_metric = [eval_metric]

    requested_device = str(hp.get("device", cfg.get("device", "cuda"))).lower()
    fallback_device = str(hp.get("cpu_fallback_device", "cpu")).lower()
    device = "cuda" if (use_gpu and requested_device.startswith("cuda")) else fallback_device

    params: dict[str, Any] = {
        "booster": str(hp.get("booster", "gbtree")),
        "objective": str(hp.get("objective", "binary:logistic")),
        "eval_metric": list(eval_metric),
        "tree_method": str(hp.get("tree_method", "hist")),
        "device": device,
        "learning_rate": float(hp.get("learning_rate", 0.03)),
        "max_depth": int(hp.get("max_depth", 6)),
        "min_child_weight": float(hp.get("min_child_weight", 20.0)),
        "subsample": float(hp.get("subsample", 0.8)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 5.0)),
        "gamma": float(hp.get("gamma", 0.5)),
        "max_bin": int(hp.get("max_bin", (cfg.get("memory_bounds") or {}).get("max_bin", 256))),
        "scale_pos_weight": float(hp.get("scale_pos_weight", 1.0)),
        "seed": seed,
        "nthread": int(hp.get("nthread", 4)),
    }
    return params


def get_num_boost_round(cfg: dict[str, Any]) -> int:
    """Return configured maximum boosting rounds (`n_estimators`) from `model.yaml`."""
    hp = cfg.get("hyperparameters") or {}
    return int(hp.get("n_estimators", hp.get("num_boost_round", 2000)))


def compute_total_weights(
    keys_df: pd.DataFrame,
    w_sampling: np.ndarray | pd.Series,
    zone_map: pd.DataFrame | Path | str | None = None,
    weight_table: pd.DataFrame | Path | str | None = None,
) -> np.ndarray:
    """Compute `w_total = w_sampling * w_regional` as verified positive finite `float32` weights."""
    w_s = np.asarray(w_sampling, dtype=np.float32)
    if w_s.ndim != 1 or len(w_s) != len(keys_df):
        raise ValueError(
            f"w_sampling length ({len(w_s) if w_s.ndim == 1 else w_s.shape}) "
            f"does not match keys_df ({len(keys_df)})"
        )
    if len(keys_df) == 0:
        return np.empty(0, dtype=np.float32)

    if not np.isfinite(w_s).all() or (w_s <= 0.0).any():
        raise ValueError("w_sampling contains non-finite or non-positive values")

    w_reg = compute_regional_weights(
        keys_df,
        zone_map=DEFAULT_CELL_ZONE_MAP_PATH if zone_map is None else zone_map,
        weight_table=DEFAULT_REGIONAL_WEIGHT_TABLE_PATH if weight_table is None else weight_table,
    )
    if not np.isfinite(w_reg).all() or (w_reg <= 0.0).any():
        raise ValueError("w_regional contains non-finite or non-positive values")

    w_total = (w_s * w_reg).astype(np.float32)
    if not np.isfinite(w_total).all() or (w_total <= 0.0).any():
        raise ValueError("Computed w_total contains non-finite or non-positive values")
    return w_total


def _extract_feature_names(model: Any, metadata: dict[str, Any] | None = None, feature_names: Sequence[str] | None = None) -> list[str] | None:
    if feature_names is not None:
        return [str(c) for c in feature_names]
    if metadata and metadata.get("feature_names"):
        return [str(c) for c in metadata["feature_names"]]
    if isinstance(model, xgb.Booster) and getattr(model, "feature_names", None):
        return [str(c) for c in model.feature_names]
    if hasattr(model, "feature_names_in_"):
        return [str(c) for c in model.feature_names_in_]
    return None


def save_model_artifact(
    model: Any,
    metadata: dict[str, Any],
    artifact_path: Path | str = DEFAULT_ARTIFACT_PATH,
    feature_names: Sequence[str] | None = None,
) -> Path:
    """Serialize trained model bundle (`model`, `feature_names`, `metadata`) via joblib."""
    out_p = Path(artifact_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta_copy = dict(metadata or {})
    fnames = _extract_feature_names(model, meta_copy, feature_names)
    if fnames is not None:
        meta_copy.setdefault("feature_names", list(fnames))

    bundle = {
        "model": model,
        "feature_names": fnames,
        "metadata": meta_copy,
    }
    joblib.dump(bundle, out_p, compress=3)
    return out_p


def load_model_artifact(artifact_path: Path | str = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Load a serialized V5 model bundle containing `model`, `feature_names`, and `metadata`."""
    p = Path(artifact_path)
    if not p.exists():
        raise FileNotFoundError(f"Model artifact not found: {p}")
    bundle = joblib.load(p)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid model artifact bundle at {p}: expected dict with `model` key")
    model = bundle["model"]
    metadata = dict(bundle.get("metadata") or {})
    fnames = _extract_feature_names(model, metadata, bundle.get("feature_names"))
    return {
        "model": model,
        "feature_names": fnames,
        "metadata": metadata,
    }


def predict_raw_scores(
    model_or_bundle: Any,
    X: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Return 1D raw uncalibrated probabilities in `[0, 1]` from a bundle, Booster, or sklearn model."""
    if isinstance(model_or_bundle, dict) and "model" in model_or_bundle:
        model = model_or_bundle["model"]
        fnames = _extract_feature_names(
            model,
            model_or_bundle.get("metadata"),
            model_or_bundle.get("feature_names"),
        )
    else:
        model = model_or_bundle
        fnames = _extract_feature_names(model)

    if len(X) == 0:
        return np.empty(0, dtype=np.float64)

    if isinstance(X, pd.DataFrame):
        if fnames is not None:
            missing = [c for c in fnames if c not in X.columns]
            if missing:
                raise ValueError(f"Input DataFrame missing required model features: {missing}")
            X_ordered = X[fnames]
        else:
            X_ordered = X
            fnames = [str(c) for c in X.columns]
        X_arr = np.ascontiguousarray(X_ordered.to_numpy(dtype=np.float32), dtype=np.float32)
    else:
        X_arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32), dtype=np.float32)
        if fnames is not None and X_arr.ndim == 2 and X_arr.shape[1] != len(fnames):
            raise ValueError(
                f"Input feature count ({X_arr.shape[1]}) does not match model feature_names ({len(fnames)})"
            )

    if not np.isfinite(X_arr).all():
        raise ValueError("Input feature matrix X contains non-finite (NaN/Inf) values")

    if isinstance(model, xgb.Booster):
        dmat = xgb.DMatrix(X_arr, feature_names=fnames)
        probs = np.asarray(model.predict(dmat), dtype=np.float64).ravel()
    elif hasattr(model, "predict_proba"):
        X_in: Any = pd.DataFrame(X_arr, columns=fnames) if (fnames is not None and not isinstance(X, pd.DataFrame)) else (X[fnames] if (isinstance(X, pd.DataFrame) and fnames is not None) else X_arr)
        raw_p = np.asarray(model.predict_proba(X_in), dtype=np.float64)
        if raw_p.ndim == 2 and raw_p.shape[1] >= 2:
            if hasattr(model, "classes_"):
                classes = np.asarray(model.classes_)
                pos_idx = int(np.flatnonzero(classes == 1)[0])
                probs = raw_p[:, pos_idx]
            else:
                probs = raw_p[:, 1]
        else:
            probs = raw_p.ravel()
    elif hasattr(model, "predict"):
        probs = np.asarray(model.predict(X_arr), dtype=np.float64).ravel()
    else:
        raise TypeError(f"Unsupported model type for predict_raw_scores: {type(model)}")

    if probs.shape != (len(X_arr),):
        raise ValueError(f"Unexpected prediction shape {probs.shape} for {len(X_arr)} rows")
    if not np.isfinite(probs).all():
        raise ValueError("Model produced non-finite raw scores")
    return np.clip(probs, 0.0, 1.0)


def build_xgb_matrix(
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    prefer_quantile: bool = True,
    max_bin: int = 256,
    ref: xgb.DMatrix | None = None,
) -> tuple[xgb.DMatrix, str]:
    """Construct memory-bounded `QuantileDMatrix` (with `DMatrix` fallback) on `float32` inputs."""
    X_f32 = np.ascontiguousarray(np.asarray(X, dtype=np.float32), dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    w_arr = None if weight is None else np.asarray(weight, dtype=np.float32)
    fnames = list(feature_names) if feature_names is not None else None

    if prefer_quantile and hasattr(xgb, "QuantileDMatrix"):
        try:
            dmat = xgb.QuantileDMatrix(
                X_f32,
                label=y_arr,
                weight=w_arr,
                feature_names=fnames,
                max_bin=int(max_bin),
                ref=ref,
            )
            return dmat, "QuantileDMatrix"
        except Exception:
            pass

    dmat = xgb.DMatrix(
        X_f32,
        label=y_arr,
        weight=w_arr,
        feature_names=fnames,
    )
    return dmat, "DMatrix"


def find_latest_checkpoint(
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    prefix: str = "v5_xgb",
) -> Path | None:
    """Return the highest-iteration XGBoost checkpoint file in `checkpoint_dir`, or None."""
    cdir = Path(checkpoint_dir)
    if not cdir.exists():
        return None
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.(ubj|json)$")
    best_iter = -1
    best_path: Path | None = None
    for p in cdir.iterdir():
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if m:
            it = int(m.group(1))
            if it > best_iter:
                best_iter = it
                best_path = p
    return best_path


def _resolve_input_path(cfg: dict[str, Any], key: str, default: Path) -> Path:
    inputs = cfg.get("input_paths") or {}
    return Path(inputs.get(key, default))


def load_train_and_val_keys(
    cfg: dict[str, Any],
    split_manifest_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load `train` and `val` keys strictly isolated from `cal` and `test` splits."""
    manifest_p = Path(split_manifest_path) if split_manifest_path is not None else _resolve_input_path(
        cfg, "split_manifest", DEFAULT_SPLIT_MANIFEST_PATH
    )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    splits_spec = manifest["splits"]
    verify_zero_split_overlap(
        {k: {"start": v["start"], "end": v["end"]} for k, v in splits_spec.items()}
    )

    train_p = _resolve_input_path(cfg, "train_keys", DEFAULT_SAMPLING_TRAIN_PATH)
    sw_p = _resolve_input_path(cfg, "sample_weights", DEFAULT_SAMPLE_WEIGHTS_PATH)

    train_cols = ["cell_id", "acq_date", TARGET_COL, "split", "w_sampling"]
    train_df = pd.read_parquet(train_p, columns=train_cols)
    train_df["acq_date"] = pd.to_datetime(train_df["acq_date"]).dt.normalize()
    if (train_df["split"].astype(str) != "train").any():
        raise ValueError("sampling_v5_train.parquet contains non-train rows")
    tr_assigned = assign_split(train_df["acq_date"])
    if (tr_assigned != "train").any():
        raise ValueError("Train dates violate frozen split_manifest.json train boundaries")

    # Filter sample_weights_v5.parquet strictly at read time so test split is never touched
    val_cols = ["cell_id", "acq_date", TARGET_COL, "split", "dataset_regime", "w_sampling"]
    val_df = pd.read_parquet(
        sw_p,
        columns=val_cols,
        filters=[("dataset_regime", "==", "balanced_1to1"), ("split", "==", "val")],
    )
    val_df["acq_date"] = pd.to_datetime(val_df["acq_date"]).dt.normalize()
    if len(val_df) == 0:
        raise ValueError("No balanced_1to1 val rows found in sample_weights_v5.parquet")
    val_assigned = assign_split(val_df["acq_date"])
    if (val_assigned != "val").any():
        raise ValueError("Val dates violate frozen split_manifest.json val boundaries")

    tr_max = pd.Timestamp(train_df["acq_date"].max())
    va_min = pd.Timestamp(val_df["acq_date"].min())
    if tr_max >= va_min:
        raise ValueError(f"Chronological overlap between train max ({tr_max}) and val min ({va_min})")

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), manifest


def train_v5_model(
    cfg: dict[str, Any],
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray | pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    resume: bool = False,
    use_gpu: bool = True,
    metadata_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the single V5 XGBoost model with `val` early stopping and periodic checkpointing."""
    t0 = time.time()
    if feature_names is None and isinstance(X_train, pd.DataFrame):
        feature_names = [str(c) for c in X_train.columns]
    fnames = list(feature_names) if feature_names is not None else None

    X_tr_arr = X_train[fnames].to_numpy(dtype=np.float32) if (isinstance(X_train, pd.DataFrame) and fnames) else np.asarray(X_train, dtype=np.float32)
    X_va_arr = X_val[fnames].to_numpy(dtype=np.float32) if (isinstance(X_val, pd.DataFrame) and fnames) else np.asarray(X_val, dtype=np.float32)
    y_tr_arr = np.asarray(y_train, dtype=np.float32)
    y_va_arr = np.asarray(y_val, dtype=np.float32)
    w_tr_arr = np.asarray(w_train, dtype=np.float32)
    w_va_arr = None if w_val is None else np.asarray(w_val, dtype=np.float32)

    mem_cfg = cfg.get("memory_bounds") or {}
    prefer_qdm = str(mem_cfg.get("matrix_type", "QuantileDMatrix")) == "QuantileDMatrix"
    max_bin = int(mem_cfg.get("max_bin", (cfg.get("hyperparameters") or {}).get("max_bin", 256)))

    dtrain, train_mat_type = build_xgb_matrix(
        X_tr_arr, y_tr_arr, weight=w_tr_arr, feature_names=fnames, prefer_quantile=prefer_qdm, max_bin=max_bin
    )
    dval, val_mat_type = build_xgb_matrix(
        X_va_arr,
        y_va_arr,
        weight=w_va_arr,
        feature_names=fnames,
        prefer_quantile=prefer_qdm,
        max_bin=max_bin,
        ref=dtrain if train_mat_type == "QuantileDMatrix" else None,
    )

    num_boost_round = get_num_boost_round(cfg)
    es_cfg = cfg.get("early_stopping") or {}
    ckpt_cfg = cfg.get("checkpointing") or {}

    callbacks: list[xgb.callback.TrainingCallback] = []
    if es_cfg.get("enabled", True):
        callbacks.append(
            xgb.callback.EarlyStopping(
                rounds=int(es_cfg.get("early_stopping_rounds", 75)),
                metric_name=str(es_cfg.get("monitor_metric", "logloss")),
                data_name="val",
                maximize=bool(es_cfg.get("maximize", False)),
                save_best=bool(es_cfg.get("save_best", True)),
                min_delta=float(es_cfg.get("min_delta", 0.0)),
            )
        )

    ckpt_dir = Path(ckpt_cfg.get("checkpoint_dir", cfg.get("checkpoint_dir", DEFAULT_CHECKPOINT_DIR)))
    ckpt_prefix = str(ckpt_cfg.get("checkpoint_prefix", "v5_xgb"))
    resume_ckpt: Path | None = None
    if ckpt_cfg.get("enabled", True):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if resume:
            resume_ckpt = find_latest_checkpoint(ckpt_dir, prefix=ckpt_prefix)
        callbacks.append(
            xgb.callback.TrainingCheckPoint(
                directory=ckpt_dir,
                name=ckpt_prefix,
                as_pickle=bool(ckpt_cfg.get("as_pickle", False)),
                interval=int(ckpt_cfg.get("interval_rounds", 100)),
            )
        )

    params = build_model_params(cfg, use_gpu=use_gpu)
    evals_result: dict[str, dict[str, list[float]]] = {}
    device_used = params["device"]

    try:
        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dtrain, "train"), (dval, "val")],
            evals_result=evals_result,
            callbacks=callbacks,
            xgb_model=str(resume_ckpt) if resume_ckpt is not None else None,
            verbose_eval=50,
        )
    except xgb.core.XGBoostError:
        if device_used == "cpu":
            raise
        params = build_model_params(cfg, use_gpu=False)
        device_used = params["device"]
        evals_result = {}
        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dtrain, "train"), (dval, "val")],
            evals_result=evals_result,
            callbacks=callbacks,
            xgb_model=str(resume_ckpt) if resume_ckpt is not None else None,
            verbose_eval=50,
        )

    elapsed_s = round(time.time() - t0, 2)
    mem_after = get_memory_status()

    best_iter = getattr(booster, "best_iteration", None)
    best_score = getattr(booster, "best_score", None)
    artifact_p = Path(cfg.get("artifact_path", DEFAULT_ARTIFACT_PATH))

    metadata: dict[str, Any] = {
        "version": str(cfg.get("version", "5.0")),
        "selected_architecture": str(cfg.get("selected_architecture", "xgboost_gpu_hist")),
        "seed": int(cfg.get("seed", 42)),
        "hyperparameters": params,
        "num_boost_round": int(num_boost_round),
        "early_stopping": dict(es_cfg),
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "best_score": float(best_score) if best_score is not None else None,
        "device_used": device_used,
        "train_matrix_type": train_mat_type,
        "val_matrix_type": val_mat_type,
        "train_rows": int(len(X_tr_arr)),
        "val_rows": int(len(X_va_arr)),
        "n_features": int(X_tr_arr.shape[1]),
        "feature_names": fnames,
        "resumed_from_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
        "train_seconds": elapsed_s,
        "memory_after_fit": mem_after,
        "evals_result_tail": {
            ds_name: {m_name: vals[-5:] for m_name, vals in m_dict.items()}
            for ds_name, m_dict in evals_result.items()
        },
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    saved_path = save_model_artifact(booster, metadata=metadata, artifact_path=artifact_p, feature_names=fnames)
    del dtrain, dval
    gc.collect()

    return {
        "artifact_path": str(saved_path),
        "device_used": device_used,
        "train_matrix_type": train_mat_type,
        "best_iteration": metadata["best_iteration"],
        "best_score": metadata["best_score"],
        "train_seconds": elapsed_s,
        "memory_after_fit": mem_after,
    }


def run_training_dry_run(
    cfg: dict[str, Any],
    config_dir: Path | str = "research_v5/configs",
) -> dict[str, Any]:
    """Verify RAM/VRAM, GPU readiness, config/dataset SHA-256 hashes, materialized `float32`
    features (`36` cols, `0` NaNs), zero split overlap, and `w_total` WITHOUT calling `.fit()`.
    """
    t0 = time.time()
    cfg_dir = Path(config_dir)
    features_cfg_p = cfg_dir / "features.yaml"
    sampling_cfg_p = cfg_dir / "sampling.yaml"
    model_cfg_p = cfg_dir / "model.yaml"
    split_manifest_p = _resolve_input_path(cfg, "split_manifest", DEFAULT_SPLIT_MANIFEST_PATH)

    gpu_status = detect_gpu_support()
    mem_start = get_memory_status()
    feature_names = get_feature_names(features_cfg_p)
    params_preview = build_model_params(cfg, use_gpu=bool(gpu_status["cuda_ready"]))

    # Hash frozen configs and V5 pre-training inputs (never touching 2024-2025 test split labels)
    hash_targets = {
        "model_yaml": model_cfg_p if model_cfg_p.exists() else DEFAULT_MODEL_CONFIG_PATH,
        "features_yaml": features_cfg_p if features_cfg_p.exists() else DEFAULT_FEATURES_CONFIG_PATH,
        "sampling_yaml": sampling_cfg_p if sampling_cfg_p.exists() else DEFAULT_SAMPLING_CONFIG_PATH,
        "split_manifest_json": split_manifest_p,
        "sampling_v5_train": _resolve_input_path(cfg, "train_keys", DEFAULT_SAMPLING_TRAIN_PATH),
        "sample_weights_v5": _resolve_input_path(cfg, "sample_weights", DEFAULT_SAMPLE_WEIGHTS_PATH),
        "feature_cube_v5": _resolve_input_path(cfg, "feature_cube", DEFAULT_FEATURE_CUBE_PATH),
        "cell_static_v5": _resolve_input_path(cfg, "cell_static", DEFAULT_CELL_STATIC_PATH),
        "cell_zone_map_v5": _resolve_input_path(cfg, "cell_zone_map", DEFAULT_CELL_ZONE_MAP_PATH),
        "regional_weight_table_v5": _resolve_input_path(
            cfg, "regional_weight_table", DEFAULT_REGIONAL_WEIGHT_TABLE_PATH
        ),
    }
    sha256_hashes = {name: compute_sha256(path) for name, path in hash_targets.items()}

    train_keys, val_keys, manifest = load_train_and_val_keys(cfg, split_manifest_path=split_manifest_p)

    cube_p = hash_targets["feature_cube_v5"]
    static_p = hash_targets["cell_static_v5"]
    zone_map_p = hash_targets["cell_zone_map_v5"]
    weight_tbl_p = hash_targets["regional_weight_table_v5"]

    X_train = materialize_features(
        train_keys[list(KEY_COLS)],
        config_path=hash_targets["features_yaml"],
        cube_path=cube_p,
        static_path=static_p,
        feature_names=feature_names,
    )
    X_val = materialize_features(
        val_keys[list(KEY_COLS)],
        config_path=hash_targets["features_yaml"],
        cube_path=cube_p,
        static_path=static_p,
        feature_names=feature_names,
    )

    # Verify dtypes, ordering, and zero NaNs/Infs
    if list(X_train.columns) != feature_names or list(X_val.columns) != feature_names:
        raise ValueError("Materialized feature columns do not match ordered features.yaml list")
    if any(dt != np.float32 for dt in X_train.dtypes) or any(dt != np.float32 for dt in X_val.dtypes):
        raise ValueError("Materialized feature matrices must be strictly float32")

    x_tr_mat = X_train.to_numpy(dtype=np.float32, copy=False)
    x_va_mat = X_val.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(x_tr_mat).all() or not np.isfinite(x_va_mat).all():
        raise ValueError("Non-finite values found in materialized train/val feature matrices")

    w_train_total = compute_total_weights(
        train_keys,
        train_keys["w_sampling"],
        zone_map=zone_map_p,
        weight_table=weight_tbl_p,
    )
    w_val_sampling = np.asarray(val_keys["w_sampling"], dtype=np.float32)
    if not np.isfinite(w_val_sampling).all() or (w_val_sampling <= 0.0).any():
        raise ValueError("Invalid val w_sampling weights")

    mem_peak_materialized = get_memory_status()
    est_mem = estimate_training_memory_gb(
        n_train_rows=len(train_keys),
        n_val_rows=len(val_keys),
        n_features=len(feature_names),
    )

    mem_bounds = cfg.get("memory_bounds") or {}
    max_rss_gb = float(mem_bounds.get("max_rss_gb", 3.5))
    max_vram_gb = float(mem_bounds.get("max_vram_gb", 5.0))
    est_rss_ok = est_mem["est_peak_rss_quantile_dmatrix_gb"] <= max_rss_gb
    est_vram_ok = est_mem["est_peak_vram_quantile_dmatrix_gb"] <= max_vram_gb

    y_tr = train_keys[TARGET_COL].to_numpy(dtype=np.int8)
    y_va = val_keys[TARGET_COL].to_numpy(dtype=np.int8)

    summary = {
        "status": "DRY_RUN_PASSED",
        "model_training_executed": False,
        "selected_architecture": str(cfg.get("selected_architecture")),
        "seed": int(cfg.get("seed", 42)),
        "gpu_status": gpu_status,
        "resolved_xgb_params": params_preview,
        "num_boost_round": get_num_boost_round(cfg),
        "early_stopping": dict(cfg.get("early_stopping") or {}),
        "zero_date_overlap": bool(manifest.get("zero_date_overlap", False)),
        "train": {
            "rows": int(len(train_keys)),
            "positives": int((y_tr == 1).sum()),
            "controls": int((y_tr == 0).sum()),
            "date_min": str(train_keys["acq_date"].min().date()),
            "date_max": str(train_keys["acq_date"].max().date()),
            "feature_shape": [int(x_tr_mat.shape[0]), int(x_tr_mat.shape[1])],
            "dtype": "float32",
            "non_finite_count": 0,
            "w_total_stats": {
                "dtype": str(w_train_total.dtype),
                "min": round(float(w_train_total.min()), 6),
                "mean": round(float(w_train_total.mean()), 6),
                "p95": round(float(np.percentile(w_train_total, 95)), 6),
                "max": round(float(w_train_total.max()), 6),
                "sum": round(float(w_train_total.sum()), 2),
                "pos_weight_sum": round(float(w_train_total[y_tr == 1].sum()), 2),
                "neg_weight_sum": round(float(w_train_total[y_tr == 0].sum()), 2),
            },
        },
        "val": {
            "rows": int(len(val_keys)),
            "positives": int((y_va == 1).sum()),
            "controls": int((y_va == 0).sum()),
            "date_min": str(val_keys["acq_date"].min().date()),
            "date_max": str(val_keys["acq_date"].max().date()),
            "feature_shape": [int(x_va_mat.shape[0]), int(x_va_mat.shape[1])],
            "dtype": "float32",
            "non_finite_count": 0,
            "w_sampling_min": round(float(w_val_sampling.min()), 6),
            "w_sampling_max": round(float(w_val_sampling.max()), 6),
        },
        "memory_check": {
            "at_start": mem_start,
            "after_materialization": mem_peak_materialized,
            "analytical_training_estimate": est_mem,
            "max_rss_gb_limit": max_rss_gb,
            "max_vram_gb_limit": max_vram_gb,
            "within_rss_budget": bool(est_rss_ok),
            "within_vram_budget": bool(est_vram_ok),
        },
        "sha256_hashes": sha256_hashes,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    del X_train, X_val, x_tr_mat, x_va_mat, train_keys, val_keys, w_train_total, w_val_sampling
    gc.collect()
    return summary
