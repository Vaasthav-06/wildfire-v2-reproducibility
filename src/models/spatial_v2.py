"""Auditable rectangular spatial blocks with a conservative angular buffer."""
import numpy as np
import pandas as pd


def spatial_fold(frame, lat_min, lon_min, block_size, held_block, buffer_degrees):
    if block_size <= 0 or buffer_degrees < 0:
        raise ValueError('Block size must be positive and buffer nonnegative')
    lat, lon = frame.latitude.to_numpy(), frame.longitude.to_numpy()
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError('Coordinates must be finite')
    y = np.floor((lat - lat_min) / block_size).astype(int)
    x = np.floor((lon - lon_min) / block_size).astype(int)
    held_y, held_x = held_block
    test = (y == held_y) & (x == held_x)
    lo_lat, lo_lon = lat_min + held_y * block_size, lon_min + held_x * block_size
    buffered = (lat >= lo_lat-buffer_degrees) & (lat <= lo_lat+block_size+buffer_degrees) & (lon >= lo_lon-buffer_degrees) & (lon <= lo_lon+block_size+buffer_degrees)
    train = ~buffered
    result = pd.DataFrame({'block_y': y, 'block_x': x, 'role': np.where(test, 'test', np.where(train, 'train', 'buffer'))}, index=frame.index)
    if not test.any() or not train.any():
        raise ValueError('Spatial fold must contain test and training observations')
    return result
