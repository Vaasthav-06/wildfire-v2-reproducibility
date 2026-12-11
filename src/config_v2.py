"""Load central v2 pipeline settings and resolve paths from one YAML file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Keep joblib physical-core lookup quiet and bounded on Windows
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "pipeline_v2.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Read YAML settings and resolve all relative paths against ROOT_DIR."""
    cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    paths = cfg["paths"]
    resolved_paths: dict[str, Any] = {}
    for key, val in paths.items():
        if key == "firms_sources":
            resolved_paths[key] = [
                {"path": _resolve(item["path"]), "label": item["label"]}
                for item in val
            ]
        elif isinstance(val, str):
            resolved_paths[key] = _resolve(val)
        else:
            resolved_paths[key] = val

    cfg["paths"] = resolved_paths
    cfg["root_dir"] = ROOT_DIR
    cfg["config_path"] = cfg_file
    return cfg


def _resolve(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    """Create only v2 output and log directories (never touch raw/legacy dirs)."""
    for key in ("data_v2_dir", "models_v2_dir", "results_v2_dir", "logs_dir"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
