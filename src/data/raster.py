"""Local raster sampling with CRS, extent and nodata checks."""
import numpy as np
import rasterio
from rasterio.warp import transform


def sample_raster(path, longitude, latitude):
    xs, ys = list(longitude), list(latitude)
    if len(xs) != len(ys):
        raise ValueError('Coordinate lengths must match')
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f'Raster CRS missing: {path}')
        if src.crs.to_epsg() != 4326:
            xs, ys = transform('EPSG:4326', src.crs, xs, ys)
        result = []
        for (x, y), value in zip(zip(xs, ys), src.sample(zip(xs, ys), masked=True)):
            inside = src.bounds.left <= x < src.bounds.right and src.bounds.bottom < y <= src.bounds.top
            result.append(float(value[0]) if inside and not np.ma.is_masked(value[0]) else np.nan)
    return np.asarray(result)
