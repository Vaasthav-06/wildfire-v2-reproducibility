"""Sample unique non-detected grid-days; these are not verified absences.

The eligible population is limited by the retained land-cover raster and the
same geographic filter applied to historical detections. Sampling is matched
by date, with an optional one-cell exclusion around detections. Observation
coverage and natural prevalence remain unknown.
"""
import numpy as np
import pandas as pd
from loguru import logger
from src.config import DATA_RAW, RANDOM_SEED
from src.data.nasa_firms import _vectorised_landmass_filter

GRID_RESOLUTION = 0.25


def _snap_to_grid(series, resolution=GRID_RESOLUTION):
    return (np.floor(series / resolution + 0.5) * resolution).round(2)


def build_fire_index(df_fire):
    return set(zip(_snap_to_grid(df_fire.latitude), _snap_to_grid(df_fire.longitude),
                   pd.to_datetime(df_fire.acq_date).dt.strftime('%Y-%m-%d')))


def build_india_grid(resolution=GRID_RESOLUTION, era5_lookup=None):
    if era5_lookup is None:
        raise ValueError('ERA5 axes are required to construct the eligible grid')
    import rasterio
    from rasterio.warp import transform
    lat = np.asarray(era5_lookup.ds_instant.latitude.values)
    lon = np.asarray(era5_lookup.ds_instant.longitude.values)
    xx, yy = np.meshgrid(lon, lat)
    grid = pd.DataFrame({'latitude': yy.ravel(), 'longitude': xx.ravel()})
    grid = grid.loc[_vectorised_landmass_filter(grid)].copy()
    with rasterio.open(DATA_RAW / 'esa_landcover_india.vrt') as src:
        if src.crs is None:
            raise ValueError('Land-cover raster has no CRS')
        xs, ys = grid.longitude.tolist(), grid.latitude.tolist()
        if src.crs.to_epsg() != 4326:
            xs, ys = transform('EPSG:4326', src.crs, xs, ys)
        valid_classes = {10, 20, 30, 40, 50, 60, 70, 90, 95, 100}
        keep = []
        for (x, y), value in zip(zip(xs, ys), src.sample(zip(xs, ys), masked=True)):
            inside = src.bounds.left <= x < src.bounds.right and src.bounds.bottom < y <= src.bounds.top
            keep.append(inside and not np.ma.is_masked(value[0]) and int(value[0]) in valid_classes)
    return grid.loc[keep].reset_index(drop=True)


def generate_date_conditional_negatives(df_fire, n_negatives, random_seed=RANDOM_SEED,
                                        max_attempts_multiplier=5, era5_lookup=None,
                                        exclusion_cells=1):
    if n_negatives != len(df_fire):
        raise ValueError('Date-matched sampling requires one candidate per positive')
    grid = build_india_grid(era5_lookup=era5_lookup)
    if grid.empty:
        raise ValueError('No eligible land cells; check local raster coverage')
    rng = np.random.default_rng(random_seed)
    fire = df_fire.copy()
    fire['acq_date'] = pd.to_datetime(fire.acq_date).dt.strftime('%Y-%m-%d')
    fire['latitude'] = _snap_to_grid(fire.latitude)
    fire['longitude'] = _snap_to_grid(fire.longitude)
    rows = []
    for date, group in fire.groupby('acq_date', sort=True):
        excluded = set()
        for lat, lon in zip(group.latitude, group.longitude):
            for dy in range(-exclusion_cells, exclusion_cells + 1):
                for dx in range(-exclusion_cells, exclusion_cells + 1):
                    excluded.add((round(lat + dy * GRID_RESOLUTION, 2), round(lon + dx * GRID_RESOLUTION, 2)))
        eligible = grid.loc[[(round(lat, 2), round(lon, 2)) not in excluded for lat, lon in zip(grid.latitude, grid.longitude)]]
        count = len(group)
        if len(eligible) < count:
            raise ValueError(f'{date}: insufficient eligible background cells ({len(eligible)} < {count})')
        chosen = eligible.iloc[rng.choice(len(eligible), count, replace=False)].copy()
        chosen['acq_date'] = date
        chosen['fire_detected'] = 0
        chosen['background_inclusion_probability'] = count / len(eligible)
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['latitude', 'longitude', 'acq_date', 'fire_detected', 'background_inclusion_probability'])


def build_balanced_dataset(df_fire, era5_lookup, n_negatives=None, random_seed=RANDOM_SEED, weather_lag_days=0):
    positives = df_fire.copy()
    positives['latitude'] = _snap_to_grid(positives.latitude)
    positives['longitude'] = _snap_to_grid(positives.longitude)
    positives['acq_date'] = pd.to_datetime(positives.acq_date).dt.normalize()
    positives = positives.drop_duplicates(['latitude', 'longitude', 'acq_date']).copy()
    if n_negatives is not None and n_negatives != len(df_fire):
        raise ValueError('Custom sample sizes are not supported by date-matched sampling')
    negatives = generate_date_conditional_negatives(positives, len(positives), random_seed, era5_lookup=era5_lookup)
    negatives = era5_lookup.enrich_dataframe(negatives, date_col='acq_date', lag_days=weather_lag_days)
    if negatives[['temp', 'humidity', 'wind', 'vpd']].isna().any().any():
        raise ValueError('Background weather is missing; inspect ERA5 coverage before building')
    positives['fire_detected'] = 1
    positives['background_inclusion_probability'] = np.nan
    logger.info('Labels denote retained FIRMS detections versus sampled non-detections; prevalence is not estimated')
    return pd.concat([positives, negatives], ignore_index=True).sample(frac=1, random_state=random_seed).reset_index(drop=True)
