"""Canonical cell IDs derived from the actual ERA5 axes."""
import hashlib
import numpy as np
import pandas as pd


class WeatherGrid:
    def __init__(self, latitudes, longitudes):
        self.axis_hashes = {name: hashlib.sha256(np.asarray(axis, dtype='<f8').tobytes()).hexdigest()
                            for name, axis in [('latitude', latitudes), ('longitude', longitudes)]}
        self.lat = np.sort(np.asarray(latitudes, dtype=float))
        self.lon = np.sort(np.asarray(longitudes, dtype=float))
        if self.lat.ndim != 1 or self.lon.ndim != 1:
            raise ValueError('ERA5 axes must be one dimensional')
        if np.any(abs(self.lat) > 90) or np.any(self.lon < -180) or np.any(self.lon > 180):
            raise ValueError('Expected latitude [-90,90], longitude [-180,180]; no implicit wrapping')
        for axis in (self.lat, self.lon):
            if len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError('ERA5 axes must have at least two finite unique coordinates')
        self.grid_id = hashlib.sha256(self.lat.astype('<f8').tobytes() + self.lon.astype('<f8').tobytes()).hexdigest()[:16]

    def assert_axes(self, latitudes, longitudes):
        other = WeatherGrid(latitudes, longitudes)
        if not np.array_equal(self.lat, other.lat) or not np.array_equal(self.lon, other.lon):
            raise ValueError('ERA5 axis mismatch')
        return other.axis_hashes

    def metadata(self):
        return {'grid_id': self.grid_id, 'grid_version': '2.1', 'axis_hashes': self.axis_hashes,
                'longitude_convention': '[-180,180]; no implicit wrapping',
                'tie_rule': 'lower coordinate', 'boundary_rule': 'inclusive half-cell outer edges'}

    @staticmethod
    def _nearest(axis, values):
        values = np.asarray(values, dtype=float)
        idx = np.searchsorted(axis, values)
        left, right = np.clip(idx - 1, 0, len(axis)-1), np.clip(idx, 0, len(axis)-1)
        # Exact halfway ties choose the lower coordinate on either axis.
        selected = np.where(np.abs(values-axis[left]) <= np.abs(axis[right]-values), left, right)
        inside = np.isfinite(values) & (values >= axis[0] - (axis[1]-axis[0])/2) & (values <= axis[-1] + (axis[-1]-axis[-2])/2)
        return selected, inside

    def map_points(self, latitude, longitude):
        lat_idx, lat_ok = self._nearest(self.lat, latitude)
        lon_idx, lon_ok = self._nearest(self.lon, longitude)
        ok = lat_ok & lon_ok
        result = pd.DataFrame({'lat_index': lat_idx, 'lon_index': lon_idx, 'latitude': self.lat[lat_idx], 'longitude': self.lon[lon_idx], 'grid_valid': ok})
        result['cell_id'] = [f'{self.grid_id}:{i}:{j}' if valid else None for i, j, valid in zip(lat_idx, lon_idx, ok)]
        return result

    def cells(self):
        lat, lon = np.meshgrid(self.lat, self.lon, indexing='ij')
        return self.map_points(lat.ravel(), lon.ravel())
