from pathlib import Path
from dotenv import load_dotenv
import os
from src.feature_contract import FEATURE_COLS, TARGET_COL

load_dotenv()

# ── Root paths ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_RAW = ROOT_DIR / os.getenv("DATA_RAW_DIR", "data/raw")
DATA_PROCESSED = ROOT_DIR / os.getenv("DATA_PROCESSED_DIR", "data/processed")
DATA_CACHE = ROOT_DIR / os.getenv("DATA_CACHE_DIR", "data/cache")
MODELS_DIR = ROOT_DIR / os.getenv("MODELS_DIR", "models")

# ── New Artifact Outputs ─────────────────────────────────────
OUTPUTS_DIR = ROOT_DIR / "outputs"
EVAL_DIR = OUTPUTS_DIR / "model_evaluation"
SHAP_DIR = OUTPUTS_DIR / "shap_analysis"
COMPARISON_DIR = OUTPUTS_DIR / "model_comparison"
LOGS_DIR = ROOT_DIR / "logs"

# ── Ensure dirs exist ────────────────────────────────────────
DATA_V2 = ROOT_DIR / os.getenv("DATA_V2_DIR", "data/v2")
OUTPUTS_V2 = ROOT_DIR / os.getenv("OUTPUTS_V2_DIR", "outputs/v2")
SMOKE = os.getenv("SMOKE", "0").lower() in {"1", "true", "yes"}
EVI_MAX_AGE_DAYS = int(os.getenv("EVI_MAX_AGE_DAYS", "62"))
EVI_AVAILABILITY_DELAY_DAYS = int(os.getenv("EVI_AVAILABILITY_DELAY_DAYS", "0"))

# ── API ──────────────────────────────────────────────────────
NASA_FIRMS_API_KEY = os.getenv("NASA_FIRMS_API_KEY", "")
OPEN_METEO_BASE_URL = os.getenv("OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1/forecast")
OPEN_METEO_ARCHIVE_URL = os.getenv("OPEN_METEO_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive")

# ── India bounding box ───────────────────────────────────────
INDIA_BOUNDS = {
    "lat_min": 8.0,
    "lat_max": 37.6,
    "lon_min": 68.1,
    "lon_max": 97.4,
}

# ── Feature columns (Real Data Only) ─────────────────────────

# ── Model ────────────────────────────────────────────────────
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
CV_FOLDS = int(os.getenv("CV_FOLDS", 5))

# ── Inference grid ───────────────────────────────────────────
GRID_RESOLUTION = 0.5  
RISK_THRESHOLD_HIGH = 0.50
RISK_THRESHOLD_CRITICAL = 0.80

# ── Training ─────────────────────────────────────────────────
CV_SAMPLE_SIZE = 200_000  
SHAP_SAMPLE = 5_000
