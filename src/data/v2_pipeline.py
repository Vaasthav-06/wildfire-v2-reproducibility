"""Local-only v2 feature operations. Non-detections are not true absences."""
import numpy as np
import pandas as pd
from src.data.grid import WeatherGrid
from src.feature_contract import FEATURE_COLS, RANGES, WEIGHT_COL, UNITS, LAND_COVER_CODES


def labels(firms, grid):
    frame = firms.reset_index(drop=True).copy()
    for col in ('latitude', 'longitude', 'acq_date'):
        if col not in frame:
            raise ValueError(f'Missing FIRMS column: {col}')
    if 'fire_detected' in frame and not frame.fire_detected.eq(1).all():
        raise ValueError('Conflicting labels: all-cause detection input must contain only positives')
    mapped = grid.map_points(pd.to_numeric(frame.latitude, errors='coerce'), pd.to_numeric(frame.longitude, errors='coerce'))
    if 'source_id' not in frame:
        frame['source_id'] = ['UNAVAILABLE:row:' + str(i) for i in frame.index]
    frame['cell_id'] = mapped.cell_id
    frame['acq_date'] = pd.to_datetime(frame.acq_date, errors='coerce').dt.normalize()
    valid = frame.cell_id.notna() & frame.acq_date.notna()
    dropped = int((~valid).sum())
    keys = frame.loc[valid].groupby(['cell_id', 'acq_date'], as_index=False).agg(source_ids=('source_id', lambda s: '|'.join(sorted(set(map(str, s))))), detection_count=('source_id', 'size'))
    keys['fire_detected'] = 1
    return keys, {'invalid_rows': dropped, 'invalid_coordinate_rows': int(mapped.cell_id.isna().sum()),
                  'invalid_date_rows': int(frame.acq_date.isna().sum()), 'input_rows': len(frame),
                  'duplicate_detections': int(valid.sum() - len(keys)),
                  'rejected': frame.loc[~valid, ['source_id', 'cell_id', 'acq_date']].astype(str).to_dict('records')}


def sample_background(positives, cells, seed=42, exclusion_cells=1, all_detections=None, temporal_buffer_days=0):
    if exclusion_cells < 0 or temporal_buffer_days < 0 or not len(cells):
        raise ValueError('A nonempty eligible frame and nonnegative exclusion buffers are required')
    if cells.cell_id.duplicated().any() or positives.duplicated(['cell_id', 'acq_date']).any():
        raise ValueError('Duplicate or conflicting canonical keys')
    detections = positives if all_detections is None else all_detections
    if not set(detections.cell_id).issubset(set(cells.cell_id)):
        raise ValueError('Detection outside eligible region: define the full exclusion frame first')
    rng = np.random.default_rng(seed)
    all_cells = cells.set_index('cell_id', drop=False)
    results = []
    positives = positives.copy()
    positives[WEIGHT_COL] = 1.0
    positives['inclusion_probability'] = 1.0
    positives['eligible_background_count'] = np.nan
    for day, group in positives.groupby('acq_date', sort=True):
        nearby = abs(pd.to_datetime(detections.acq_date) - day) <= pd.Timedelta(days=temporal_buffer_days)
        p = all_cells.loc[detections.loc[nearby, 'cell_id']]
        candidates = cells.copy()
        eligible = np.ones(len(candidates), dtype=bool)
        for lat, lon in zip(p.lat_index, p.lon_index):
            eligible &= ~((abs(candidates.lat_index.to_numpy()-lat) <= exclusion_cells) & (abs(candidates.lon_index.to_numpy()-lon) <= exclusion_cells))
        available = candidates.loc[eligible]
        if len(available) < len(group):
            raise ValueError(f'{day}: {len(available)} eligible background cells, need {len(group)}')
        chosen = available.iloc[rng.choice(len(available), len(group), replace=False)][['cell_id']].copy()
        chosen['acq_date'] = day
        chosen['fire_detected'] = 0
        chosen['inclusion_probability'] = len(group) / len(available)
        chosen[WEIGHT_COL] = 1 / chosen['inclusion_probability']
        chosen['eligible_background_count'] = len(available)
        results.append(chosen)
    result = pd.concat([positives, *results], ignore_index=True)
    if result.duplicated(['cell_id', 'acq_date']).any():
        raise ValueError('Duplicate or conflicting cell/date labels')
    return result


def join_weather(rows, weather):
    data = rows.copy()
    data['weather_date'] = pd.to_datetime(data.acq_date).dt.normalize() - pd.Timedelta(days=1)
    weather = weather.copy()
    weather['weather_date'] = pd.to_datetime(weather.weather_date)
    if not weather.weather_date.eq(weather.weather_date.dt.normalize()).all():
        raise ValueError('Expected exact midnight D-1 snapshot, no timestamp normalization')
    if weather.duplicated(['cell_id', 'weather_date']).any():
        raise ValueError('Duplicate weather cell/date keys')
    return data.merge(weather, on=['cell_id', 'weather_date'], how='left', validate='many_to_one')


def join_evi(rows, composites, max_age_days=62, availability_delay_days=0):
    if max_age_days < 0 or availability_delay_days < 0:
        raise ValueError('EVI age and availability delay must be nonnegative')
    c = composites.copy()
    c['composite_start'] = pd.to_datetime(c.composite_start)
    c['composite_end'] = pd.to_datetime(c.composite_end)
    if (c.composite_start >= c.composite_end).any() or c.duplicated(['cell_id', 'composite_end']).any():
        raise ValueError('Invalid or duplicate composite periods')
    established = 'available_at' in c
    if established:
        c['available_at'] = pd.to_datetime(c.available_at)
        if c.available_at.isna().any() or (c.available_at < c.composite_end).any():
            raise ValueError('Invalid EVI availability evidence')
    else:
        c['available_at'] = c.composite_end + pd.Timedelta(days=availability_delay_days)
    left = rows.copy().reset_index(drop=True)
    left['_order'] = np.arange(len(left))
    # Per-cell backward as-of joins avoid selecting a composite after the label cutoff.
    groups = []
    for cell, group in left.groupby('cell_id', sort=False):
        source = c.loc[c.cell_id == cell].drop(columns='cell_id').sort_values('available_at')
        if source.empty:
            group = group.assign(evi=np.nan, composite_start=pd.NaT, composite_end=pd.NaT, available_at=pd.NaT)
        else:
            group = pd.merge_asof(group.sort_values('acq_date'), source, left_on='acq_date', right_on='available_at', direction='backward', allow_exact_matches=True)
            stale = (group.acq_date - group.composite_end).dt.days > max_age_days
            group.loc[stale, 'evi'] = np.nan
        groups.append(group)
    if not groups:
        return left.drop(columns='_order')
    result = pd.concat(groups).sort_values('_order').drop(columns='_order').reset_index(drop=True)
    result['evi_age_days'] = (pd.to_datetime(result.acq_date) - result.composite_end).dt.total_seconds()/86400
    result['evi_max_age_days'] = max_age_days
    result['evi_availability_status'] = 'provided_local_evidence' if established else 'UNAVAILABLE; retrospective assumed delay'
    return result


def quality_report(frame, units=None):
    issues = {}
    for col in FEATURE_COLS:
        if col not in frame:
            issues[col] = {'missing_column': True}
            continue
        values = pd.to_numeric(frame[col], errors='coerce')
        bad = ~np.isfinite(values)
        if col in RANGES:
            lo, hi = RANGES[col]
            bad |= ~values.between(lo, hi)
        issues[col] = {'invalid_count': int(bad.sum()), 'missing_count': int(frame[col].isna().sum()),
                       'invalid_type_count': int((frame[col].notna() & values.isna()).sum()),
                       'unit': (units or {}).get(col, 'UNAVAILABLE')}
        if col in UNITS:
            issues[col]['unit_valid'] = (units or {}).get(col) == UNITS[col]
    land = list(LAND_COVER_CODES.values())
    issues['one_hot'] = {'invalid_count': int((~frame[land].isin([0, 1]).all(axis=1) | frame[land].sum(axis=1).ne(1)).sum()) if all(c in frame for c in land) else len(frame)}
    issues['report_version'] = '2.1'
    return issues


def extract_static(rows, elevation, land_cover):
    from src.data.raster import sample_raster
    result = rows.copy()
    result['elevation_m'] = sample_raster(elevation, rows.longitude, rows.latitude)
    codes = sample_raster(land_cover, rows.longitude, rows.latitude)
    known = np.isin(codes, list(LAND_COVER_CODES))
    for code, name in LAND_COVER_CODES.items():
        result[name] = np.where(known, (codes == code).astype(float), np.nan)
    result['static_reason'] = np.where(known, '', 'unknown_or_uncovered_land_cover')
    return result


def invalid_feature_rows(frame):
    """Return one mask for all missing, non-finite or out-of-range features."""
    invalid = pd.Series(False, index=frame.index)
    for col in FEATURE_COLS:
        if col not in frame:
            invalid[:] = True
            continue
        values = pd.to_numeric(frame[col], errors='coerce')
        bad = ~np.isfinite(values)
        if col in RANGES:
            lo, hi = RANGES[col]
            bad |= ~values.between(lo, hi)
        if col.startswith('lc_'):
            bad |= ~values.isin([0, 1])
        invalid |= bad
    land = [col for col in FEATURE_COLS if col.startswith('lc_')]
    if all(col in frame for col in land):
        invalid |= frame[land].sum(axis=1) != 1
    return invalid


def drop_report(frame, invalid, region_col='region'):
    """Record total and per-date/class/region counts without imputing."""
    details = frame[['acq_date', 'fire_detected']].copy()
    details['date'] = pd.to_datetime(details.pop('acq_date')).dt.strftime('%Y-%m-%d')
    details['region'] = frame[region_col].fillna('unknown') if region_col in frame else 'unknown'
    details['dropped'] = invalid.to_numpy(dtype=bool)
    groups = details.groupby(['date', 'region', 'fire_detected'], dropna=False)['dropped'].agg(rows='size', dropped='sum').reset_index()
    return {'input_rows': len(frame), 'dropped_rows': int(invalid.sum()), 'retained_rows': int((~invalid).sum()), 'groups': groups.to_dict('records')}
