"""Shared v2 input schema for an all-cause detected-fire cell/day target."""

FEATURE_COLS = ["month_sin", "month_cos", "temp", "humidity", "wind", "vpd", "evi", "vpd_wind", "elevation_m", "lc_tree_cover", "lc_shrubland", "lc_grassland", "lc_cropland", "lc_built_up", "lc_sparse_veg", "lc_snow_ice", "lc_water", "lc_herbaceous_wetland", "lc_mangroves", "lc_moss_lichen"]
TARGET_COL = "fire_detected"
WEIGHT_COL = "population_weight"
CONTRACT_VERSION = "2.0"
LAND_COVER_CODES = dict(zip((10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100),
                           [c for c in FEATURE_COLS if c.startswith('lc_')]))
UNITS = {"temp": "degC", "humidity": "%", "wind": "m/s", "vpd": "kPa", "evi": "unitless", "elevation_m": "m"}
RANGES = {"temp": (-80, 60), "humidity": (0, 100), "wind": (0, 100), "vpd": (0, 20), "evi": (-0.2, 1.0), "elevation_m": (-500, 9000)}
