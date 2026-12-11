import joblib
import numpy as np
import pandas as pd
import time
from pathlib import Path
from loguru import logger
from typing import Optional, Union

from src.config import (
    FEATURE_COLS,
    MODELS_DIR,
    DATA_CACHE,
    DATA_V2,
    ROOT_DIR,
    RISK_THRESHOLD_HIGH,
    RISK_THRESHOLD_CRITICAL,
)
from src.features.engineering import build_features
from src.features.shared_features import add_shared_weather_and_time_features
from src.data.evi import EVILookup
from src.inference.forecast_ingest import (
    fetch_24h_forecast,
    fetch_7day_forecast,
    build_inference_grid,
)

RISK_TIERS = {
    "low": (0.00, 0.20),
    "moderate": (0.20, 0.40),
    "high": (0.40, 0.65),
    "extreme": (0.65, 1.01),
}

def _prob_to_tier(prob: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= prob < hi:
            return tier
    return "extreme"

class WildfireInferenceEngine:
    def __init__(self, model_path: Optional[Path] = None, grid_resolution: float = 0.1):
        if model_path is None:
            v2_model = ROOT_DIR / "models" / "v2" / "production_model.pkl"
            model_path = v2_model if v2_model.exists() else (MODELS_DIR / "production_model.pkl")

        logger.info(f"Loading production model from: {model_path}")
        self._production = joblib.load(model_path)
        self.model = self._production["model"]
        self.calibrator = self._production.get("calibrator")
        self.threshold = self._production["threshold"]
        self.features = self._production["features"]
        self.best_name = self._production.get("best_single", "lightgbm")
        self.cv_results = self._production.get("cv_results", {})
        self.explainer_model = self._production.get("xgb_explainer_model") or self.model

        if hasattr(self.model, "named_estimators_"):
            for name, estimator in self.model.named_estimators_.items():
                try:
                    if 'xgb' in name.lower():
                        estimator.set_params(device='cuda')
                    elif 'lgb' in name.lower():
                        estimator.set_params(device_type='gpu')
                except Exception as e:
                    logger.debug(f"Could not set GPU params for {name}: {e}")

        self.grid_resolution = grid_resolution
        self._inference_grid = None
        self._kmtr_grid = None
        
        # Log the resolved model type for observability
        self._model_type = self._production.get(
            "model_type", type(self.model).__name__
        )
        logger.info(f"Production model type: {self._model_type}")
        
        # Initialize EVILookup handle for feature compilation
        self.evi_lookup = EVILookup()

    def get_inference_grid(self, area: Optional[dict] = None) -> pd.DataFrame:
        if self._inference_grid is None:
            v2_cache = DATA_V2 / "india_spatial_grid_v2.parquet"
            cache_path = v2_cache if v2_cache.exists() else (DATA_CACHE / "india_spatial_grid.parquet")
            if cache_path.exists():
                self._inference_grid = pd.read_parquet(cache_path)
                logger.info(f"Loaded spatial cache from {cache_path}")
            else:
                raise FileNotFoundError(f"Validated spatial feature cache missing: {cache_path}")
                
        grid = self._inference_grid.copy()
        if area:
            grid = grid[
                (grid["latitude"] >= area["lat_min"]) &
                (grid["latitude"] <= area["lat_max"]) &
                (grid["longitude"] >= area["lon_min"]) &
                (grid["longitude"] <= area["lon_max"])
            ]
            
        return grid

    def _validate_feature_schema(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.features if f not in X.columns]
        if missing:
            raise ValueError(f"SCHEMA VIOLATION: Missing features: {missing}")

        X_ordered = X[self.features].copy()
        if not np.isfinite(X_ordered.to_numpy(dtype=float)).all():
            raise ValueError("SCHEMA VIOLATION: Missing or non-finite features; no request-dependent imputation is permitted")
        return X_ordered

    def resolve_cell(self, lat: float, lon: float) -> pd.DataFrame:
        """Resolve a request to a nearby cell in the retained spatial cache."""
        grid = self.get_inference_grid()
        distances = (grid['latitude'] - lat).abs() + (grid['longitude'] - lon).abs()
        if distances.empty or not np.isfinite(distances.min()) or distances.min() > self.grid_resolution:
            raise ValueError('No spatial feature cell within the supported grid resolution')
        return grid.loc[[distances.idxmin()]].copy()

    def _score(self, df_enriched: pd.DataFrame, profiler: dict = None) -> pd.DataFrame:
        t0 = time.time()
        # Use shared v2 feature math; if EVI is already finite on the spatial cache
        # and date is past the local 2018-2025 MODIS NetCDF archive, preserve latest EVI.
        if "evi" in df_enriched.columns and np.isfinite(df_enriched["evi"]).all():
            max_evi_ym = pd.Timestamp(str(self.evi_lookup.ds.time.values[-1])[:10]).to_period("M")
            req_dates = pd.to_datetime(df_enriched["acq_date"])
            if ((req_dates.dt.to_period("M") - 1) > max_evi_ym).any():
                df_featured = add_shared_weather_and_time_features(df_enriched, date_col="acq_date")
            else:
                df_featured = build_features(df_enriched, evi_lookup=self.evi_lookup)
        else:
            df_featured = build_features(df_enriched, evi_lookup=self.evi_lookup)
        X = self._validate_feature_schema(df_featured)
        if profiler is not None:
            profiler["feature_eng_s"] = time.time() - t0
            t0 = time.time()

        fire_prob = self.model.predict_proba(X)[:, 1]
        if self.calibrator is not None:
            fire_prob = self.calibrator.predict(fire_prob)
        model_std = self._compute_model_disagreement(X)

        df_result = df_enriched.copy()
        df_result["fire_prob"] = np.round(fire_prob, 4)
        df_result["fire_pred"] = (fire_prob >= self.threshold).astype(int)
        df_result["risk_tier"] = [_prob_to_tier(p) for p in fire_prob]
        df_result["model_std"] = np.round(model_std, 4)
        
        # Compute FRI
        try:
            from src.risk.fire_risk_index import compute_fri
            fri_df = compute_fri(df_featured)
            df_result["fri"] = fri_df["fri"]
            df_result["fri_tier"] = fri_df["fri_tier"]
        except Exception as e:
            logger.error(f"Failed to compute FRI: {e}")
            df_result["fri"] = np.nan
            df_result["fri_tier"] = None
        
        
        if profiler is not None:
            profiler["xgboost_s"] = time.time() - t0

        return df_result

    def _compute_model_disagreement(self, X: pd.DataFrame) -> np.ndarray:
        """
        Estimate model disagreement (std-dev of per-member probabilities).
        Handles:
          - VotingClassifier:   iterates named_estimators_ (all base models)
          - StackingClassifier: iterates estimators_ (base models only,
            excluding the final meta-learner) to keep semantics consistent
          - Single model:       returns zero array (no disagreement)
        """
        try:
            from sklearn.ensemble import StackingClassifier as _SC

            if hasattr(self.model, "named_estimators_"):
                individual_probs = []

                if isinstance(self.model, _SC):
                    # StackingClassifier: use estimators_ (base layer only)
                    # to exclude the final LogisticRegression meta-learner.
                    for estimator in self.model.estimators_:
                        if hasattr(estimator, "predict_proba"):
                            p = estimator.predict_proba(X)[:, 1]
                            individual_probs.append(p)
                else:
                    # VotingClassifier (and any other ensemble with named_estimators_)
                    for name, estimator in self.model.named_estimators_.items():
                        if hasattr(estimator, "predict_proba"):
                            p = estimator.predict_proba(X)[:, 1]
                            individual_probs.append(p)

                if len(individual_probs) > 1:
                    return np.std(np.column_stack(individual_probs), axis=1)

            return np.full(len(X), np.nan)
        except Exception:
            logger.exception("Unable to calculate ensemble disagreement")
            return np.full(len(X), np.nan)

    def predict_now(self, grid_df: Optional[pd.DataFrame] = None, profiler: dict = None) -> pd.DataFrame:
        if grid_df is None:
            grid_df = self.get_inference_grid()
        t0 = time.time()
        df_weather = fetch_24h_forecast(grid_df)
        if profiler is not None:
            profiler["open_meteo_s"] = time.time() - t0
        return self._score(df_weather, profiler=profiler)

    def predict_7day(self, grid_df: Optional[pd.DataFrame] = None) -> list[pd.DataFrame]:
        if grid_df is None:
            grid_df = self.get_inference_grid()
        daily_frames = fetch_7day_forecast(grid_df=grid_df)
        results = []
        for day_idx, df_day in enumerate(daily_frames):
            df_scored = self._score(df_day)
            df_scored["forecast_day"] = day_idx + 1
            df_scored["forecast_date"] = df_day["acq_date"].iloc[0]
            results.append(df_scored)
        return results

    def predict_custom(self, df_weather: pd.DataFrame, profiler: dict = None) -> pd.DataFrame:
        return self._score(df_weather, profiler=profiler)

    def summary(self) -> dict:
        """
        Return a summary of the loaded production model.
        Backward-compatible: reads 'model_type' from the new bundle schema;
        falls back to the raw class name for bundles created before this change.
        """
        best_cv = self.cv_results.get(self.best_name, {}).get("cv", {})
        return {
            "model_type":   self._model_type,
            "best_single":  self.best_name,   # backward-compat alias
            "threshold":    self.threshold,
            "n_features":   len(self.features),
            "cv_auc_mean":  best_cv.get("roc_auc_mean"),
            # New diagnostic fields (present only in bundles generated after this change)
            "train_auc":      self._production.get("train_auc"),
            "test_auc":       self._production.get("test_auc"),
            "overfit_flag":   self._production.get("overfit_flag"),
            "underfit_flag":  self._production.get("underfit_flag"),
            "suspicious_flag":self._production.get("suspicious_flag"),
        }
