import argparse
import ast
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, distance_matrix
from scipy.sparse.csgraph import shortest_path


ROOT = Path(__file__).resolve().parents[1]
SHAPE = (13, 11)
SPECS = {
    'chicago': ('Chicago', '2019-09', '%m/%d/%Y %I:%M:%S %p',
                ['Trip Start Timestamp', 'Trip Seconds', 'Trip Miles', 'Fare', 'Trip ID',
                 'Pickup Centroid Longitude', 'Pickup Centroid Latitude',
                 'Dropoff Centroid Longitude', 'Dropoff Centroid Latitude',
                 'Pickup Census Tract', 'Pickup Community Area']),
    'sf': ('SF', '2023-09', '%Y/%m/%d %I:%M:%S %p',
           ['start_time_local', 'end_time_local', 'trip_distance_meters',
            'meter_fare_amount', 'qa_flags', 'pickup_location_longitude',
            'pickup_location_latitude', 'dropoff_location_longitude',
            'dropoff_location_latitude', 'vehicle_placard_number', 'driver_id']),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class CityDataPickler(pickle.Pickler):
    def reducer_override(self, value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError('City datasets must contain numeric arrays')
            # Public NumPy globals avoid the NumPy-2-only numpy._core pickle reference.
            state = (1, value.shape, value.dtype, False, value.tobytes(order='C'))
            return np.ndarray, ((0,), value.dtype), state
        return NotImplemented


def rewrite_portable_pickle(city, folder):
    class LegacyDataUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('numpy._core'):
                module = module.replace('numpy._core', 'numpy.core', 1)
            return super().find_class(module, name)

    meta_path = folder / 'metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    if metadata['city'] != city:
        raise ValueError('City metadata mismatch')
    previous = {k: dict(v) for k, v in metadata['files'].items()}
    for split in ('train', 'test'):
        path = folder / metadata['files'][split]['name']
        if sha256(path) != metadata['files'][split]['sha256']:
            raise ValueError('Dataset checksum mismatch: ' + str(path))
        with path.open('rb') as stream:
            original = LegacyDataUnpickler(stream).load()
        temporary = path.with_suffix('.pkl.tmp')
        with temporary.open('xb') as stream:
            CityDataPickler(stream, protocol=4).dump(original)
        with temporary.open('rb') as stream:
            converted = pickle.load(stream)
        if original.keys() != converted.keys():
            raise ValueError('Serialization changed dataset keys')
        for key, value in original.items():
            if isinstance(value, np.ndarray):
                other = converted[key]
                if (value.dtype != other.dtype or value.shape != other.shape
                        or not np.array_equal(value, other) or not other.flags.writeable):
                    raise ValueError('Serialization changed array: ' + key)
            elif value != converted[key]:
                raise ValueError('Serialization changed metadata: ' + key)
        temporary.replace(path)
        metadata['files'][split]['sha256'] = sha256(path)
    metadata['previous_serialization_files'] = previous
    metadata['pickle_serialization'] = 'protocol 4; public numpy.ndarray/numpy.dtype globals; no numpy._core dependency'
    temporary = meta_path.with_suffix('.json.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(meta_path)
    print(city + ': portable serialization written; arrays and dataset metadata unchanged; file hashes updated')


def number(series):
    return pd.to_numeric(series.str.replace(r'[$,]', '', regex=True), errors='coerce')


def nyc_reference():
    path = ROOT / 'data/NYU/NYU_grid143.pkl'
    with path.open('rb') as stream:
        data = pickle.load(stream)
    source = ROOT / 'tools/load_data.py'
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'load_envs_NYU143')
    body, active = [], False
    for node in function.body:
        if isinstance(node, ast.Expr) and ast.unparse(node).startswith('np.random.seed('):
            active = True
        if active and isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'driver_param' for t in node.targets):
            break
        if active:
            body.append(node)
    if not body or not isinstance(body[-1], ast.Assign) or ast.unparse(body[-1].targets[0]) != 'order_param':
        raise ValueError('NYC preprocessing boundary changed; inspect the reference loader')
    # Execute only the existing numeric demand conversion, never the simulator or a policy.
    namespace = dict(np=np, order_param=data['order'].copy(), neighbor=data['neighbor'], M=13, N=11)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), namespace)
    effective = int(namespace['order_param'].sum())
    return dict(raw_daily_demand=float(data['order'].sum()),
                effective_daily_demand=effective, drivers=2000,
                raw_same_grid_daily=float(np.trace(data['order'].sum(-1))),
                effective_same_grid_daily=float(np.trace(namespace['order_param'].sum(-1))),
                daily_orders_per_driver=effective / 2000,
                gross_random_additions=int(namespace['random_add'].sum()),
                dataset_sha256=sha256(path), loader_sha256=sha256(source))


def clean_data(path, city):
    _, month, fmt, columns = SPECS[city]
    frame = pd.read_csv(path, usecols=columns, dtype=str)
    start = pd.to_datetime(frame[columns[0]], format=fmt, errors='coerce')
    result = pd.DataFrame({'start': start})
    coord = columns[5:9]
    for key, column in zip(['ox', 'oy', 'dx', 'dy'], coord):
        result[key] = number(frame[column])
    result['fare'] = number(frame[columns[3]])
    if city == 'chicago':
        duration = number(frame['Trip Seconds']) / 60
        distance = number(frame['Trip Miles']) * 1609.344
        duplicate = frame['Trip ID'].notna() & frame['Trip ID'].duplicated()
        bad_qa = pd.Series(False, index=frame.index)
        sanity = (41.5, 42.2, -88.2, -87.2)
        result['tract'] = frame['Pickup Census Tract']
        result['community'] = frame['Pickup Community Area']
        result['reported_zero_miles'] = distance == 0
    else:
        end = pd.to_datetime(frame['end_time_local'], format=fmt, errors='coerce')
        duration = (end - start).dt.total_seconds() / 60
        distance = number(frame['trip_distance_meters'])
        duplicate = frame.duplicated()
        bad_qa = frame['qa_flags'].fillna('').str.contains(r'(?:^|-)(?:DR|FTR|ST|ET)(?:-|$)', regex=True)
        sanity = (37.0, 38.5, -123.0, -121.5)
    result['duration'] = duration
    first = pd.Timestamp(month + '-01')
    last = first + pd.offsets.MonthBegin(1)
    observed_days = set(start[(start >= first) & (start < last)].dt.day)
    if observed_days != set(range(1, 31)):
        raise ValueError('Input must contain all 30 September dates: {}'.format(sorted(observed_days)))
    filters = [
        ('outside_month_or_invalid_start', start.isna() | (start < first) | (start >= last)),
        ('duplicate', duplicate), ('excluded_quality_flag', bad_qa),
        ('invalid_duration', ~np.isfinite(duration) | (duration < 1) | (duration > 90)),
        # Chicago's delivered templates retain zero-reported-mile trips with valid duration.
        ('invalid_distance', ~np.isfinite(distance) | ((distance < 0) if city == 'chicago' else (distance <= 0))),
        ('invalid_or_outside_sanity_coordinates',
         ~result['oy'].between(sanity[0], sanity[1]) | ~result['dy'].between(sanity[0], sanity[1])
         | ~result['ox'].between(sanity[2], sanity[3]) | ~result['dx'].between(sanity[2], sanity[3])),
    ]
    keep = pd.Series(True, index=frame.index)
    stats = dict(raw_rows=len(frame), raw_start_min=str(start.min()), raw_start_max=str(start.max()),
                 outside_month_rows=int(filters[0][1].sum()), sanity_bbox_lat_lon=list(sanity), exclusions={})
    if city == 'chicago':
        raw_train = frame.loc[(start >= first) & (start < first + pd.Timedelta(days=20))]
        coordinates = ['Pickup Centroid Latitude', 'Pickup Centroid Longitude']
        repeated = raw_train.groupby(coordinates).size().sort_values(ascending=False)
        stats['raw_training_locations'] = dict(
            rows=len(raw_train), missing_tract=int(raw_train['Pickup Census Tract'].isna().sum()),
            unique_centroids=len(repeated), top_centroids=[
                dict(latitude=float(k[0]), longitude=float(k[1]), rows=int(v))
                for k, v in repeated.head(6).items()])
    for reason, bad in filters:
        stats['exclusions'][reason] = int((keep & bad).sum())
        keep &= ~bad
    data = result.loc[keep].copy()
    stats['clean_rows_before_grid'] = len(data)
    stats['clean_train_daily_before_grid'] = float((data.start.dt.day <= 20).sum() / 20)
    stats['clean_test_daily_before_grid'] = float((data.start.dt.day >= 21).sum() / 10)
    stats['fare_fit_rule'] = '0 < base/meter fare <= 500 USD; invalid fares do not remove demand'
    return data, stats


def make_grid(training):
    points = np.concatenate([training[['ox', 'oy']].to_numpy(), training[['dx', 'dy']].to_numpy()])
    bounds = np.quantile(points, [0.005, 0.995], axis=0)
    ref_lat = float(points[:, 1].mean())
    scale = np.array([111.32 * np.cos(np.deg2rad(ref_lat)), 111.32])
    lower, upper = bounds * scale
    m, n = SHAPE
    spacing = float(max((upper[1] - lower[1]) / (m - 1),
                        (upper[0] - lower[0]) / ((n - 1) * np.sqrt(3) / 2)))
    centers = np.array([[lower[0] + j * spacing * np.sqrt(3) / 2,
                         upper[1] - spacing * (i + (0.5 if j % 2 == 0 else 0))]
                        for i in range(m) for j in range(n)])
    distances = distance_matrix(centers, centers)
    touching = np.isclose(distances, spacing, rtol=1e-7, atol=1e-8)
    hops = shortest_path(touching.astype(float), directed=False, unweighted=True)
    if not np.isfinite(hops).all() or touching.sum(1).max() > 6:
        raise ValueError('Invalid geographic hex grid')
    neighbor = np.where(hops <= 8, np.rint(hops), 100).astype(np.int32)
    return centers, scale, bounds, spacing, neighbor


def overlap_weights():
    weights = np.zeros((96, 144), dtype=np.float64)
    for k in range(96):
        lo, hi = 15 * k - 7.5, 15 * k + 7.5
        for slot in range(int(np.floor(lo / 10)), int(np.ceil(hi / 10))):
            weights[k, slot % 144] += max(0, min(hi, (slot + 1) * 10) - max(lo, slot * 10)) / 15
    if not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-14):
        raise ValueError('Time overlap weights must conserve each observation interval')
    return weights


def demand_metrics(order):
    regional = order.sum(1)
    daily = regional.sum(1)
    busiest = int(daily.argmax())
    return dict(daily_demand=float(daily.sum()), busiest_region=busiest,
                busiest_daily=float(daily[busiest]), busiest_share=float(daily[busiest] / daily.sum()),
                max_regional_step=float(regional.max()), region_steps_over_100=int((regional > 100).sum()),
                zero_city_slots=int((regional.sum(0) == 0).sum()),
                same_grid_daily=float(np.trace(order.sum(-1))))


def chicago_spatial_audit(training):
    hotspot = training[training.origin == 53]
    locations = hotspot.groupby(['oy', 'ox']).agg(
        rows=('start', 'size'), missing_tract=('tract', lambda x: int(x.isna().sum())))
    locations = locations.sort_values('rows', ascending=False)
    codes, coordinates = pd.factorize(pd.MultiIndex.from_frame(training[['oy', 'ox']]))
    bins = ((training.start.dt.hour * 60 + training.start.dt.minute) // 15).to_numpy()
    counts = np.zeros((len(coordinates), 96), dtype=np.float64)
    np.add.at(counts, (codes, bins), 1)
    expected = counts @ overlap_weights() / 20
    coord, slot = np.unravel_index(expected.argmax(), expected.shape)
    return dict(region=53, training_rows=len(hotspot), daily_orders=len(hotspot) / 20,
                unique_centroids=len(locations), distinct_disclosed_tracts=int(hotspot.tract.nunique()),
                missing_tract=int(hotspot.tract.isna().sum()),
                communities={str(k): int(v) for k, v in hotspot.community.value_counts(dropna=False).items()},
                reported_zero_mile_rows=int(hotspot.reported_zero_miles.sum()),
                retained_training_zero_mile_rows=int(training.reported_zero_miles.sum()),
                location_range=hotspot[['ox', 'oy']].agg(['min', 'max']).to_dict(),
                centroids=[dict(latitude=float(k[0]), longitude=float(k[1]), rows=int(v['rows']),
                                missing_tract=int(v['missing_tract'])) for k, v in locations.iterrows()],
                max_single_centroid_step=float(expected[coord, slot]),
                max_single_centroid_lat_lon=[float(x) for x in coordinates[coord]],
                max_single_centroid_slot=int(slot))


def prepare(city, csv_path, output, reference, replace_generated=False):
    label, month, _, _ = SPECS[city]
    previous = None
    if replace_generated:
        if city != 'chicago':
            raise ValueError('Replacement is restricted to the requested Chicago temporal repair')
        previous = json.loads((output / 'metadata.json').read_text(encoding='utf-8'))
        if previous['city'] != city or previous['source_sha256'] != sha256(csv_path):
            raise ValueError('Existing city/source does not match; refusing replacement')
    elif output.exists():
        raise FileExistsError('Refusing to overwrite ' + str(output))
    data, stats = clean_data(csv_path, city)
    centers, scale, bounds, spacing, neighbor = make_grid(data[data.start.dt.day <= 20])
    in_box = np.ones(len(data), dtype=bool)
    for x, y in [('ox', 'oy'), ('dx', 'dy')]:
        in_box &= (data[x].between(bounds[0, 0], bounds[1, 0])
                   & data[y].between(bounds[0, 1], bounds[1, 1])).to_numpy()
    stats['outside_training_quantile_bbox'] = int((~in_box).sum())
    data = data.loc[in_box].copy()
    tree = cKDTree(centers)
    data['origin'] = tree.query(data[['ox', 'oy']].to_numpy() * scale)[1]
    data['destination'] = tree.query(data[['dx', 'dy']].to_numpy() * scale)[1]
    data['hop'] = neighbor[data.origin.to_numpy(), data.destination.to_numpy()]
    stats['beyond_eight_hops'] = int((data.hop == 100).sum())
    data = data[data.hop < 100].copy()
    data['slot'] = (data.start.dt.hour * 60 + data.start.dt.minute) // 10
    training = data[data.start.dt.day <= 20]
    testing = data[data.start.dt.day >= 21]
    if training.empty or testing.empty:
        raise ValueError('Empty split')
    price_rows = training[training.fare.between(0, 500, inclusive='right')]
    if price_rows.empty:
        raise ValueError('No valid training fares')
    pooled = [float(price_rows.fare.mean()), float(price_rows.fare.std(ddof=0))]
    price = np.tile(pooled, (10, 1))
    price_counts = []
    for hop in range(10):
        values = price_rows.loc[price_rows.hop == hop, 'fare']
        price_counts.append(len(values))
        if len(values):
            price[hop] = [values.mean(), values.std(ddof=0)]
    order = []
    before_metrics = {}
    for frame, days in [(training, 20), (testing, 10)]:
        counts = np.zeros((143, 143, 144), dtype=np.float64)
        np.add.at(counts, (frame.origin.to_numpy(), frame.destination.to_numpy(), frame.slot.to_numpy()), 1)
        split = 'train' if days == 20 else 'test'
        before_metrics[split] = demand_metrics(counts / days)
        if previous:
            old_path = output / previous['files'][split]['name']
            if sha256(old_path) != previous['files'][split]['sha256']:
                raise ValueError('Existing dataset checksum mismatch')
            with old_path.open('rb') as stream:
                old = pickle.load(stream)
            if (not np.array_equal(old['neighbor'], neighbor) or not np.array_equal(old['price'], price)
                    or not np.allclose(old['order'].sum(-1), counts.sum(-1) / days, rtol=0, atol=1e-10)):
                raise ValueError('Repair would change spatial OD mass, geography or prices')
        if city == 'chicago':
            minutes = frame.start.dt.hour * 60 + frame.start.dt.minute
            if (minutes % 15 != 0).any() or (frame.start.dt.second != 0).any():
                raise ValueError('Chicago timestamps are not rounded 15-minute observations')
            observed = counts[:, :, (np.arange(96) * 15) // 10]
            redistributed = np.einsum('ijk,kt->ijt', observed, overlap_weights(), optimize=True)
            if not np.allclose(redistributed.sum(-1), counts.sum(-1), rtol=0, atol=1e-8):
                raise ValueError('Time repair changed spatial OD totals')
            counts = redistributed
        order.append(counts / days)
    drivers = max(1, int(np.floor(2000 * order[0].sum() / reference['effective_daily_demand'] + 0.5)))
    stats.update(train_rows=len(training), test_rows=len(testing),
                 train_daily_demand=float(order[0].sum()), test_daily_demand=float(order[1].sum()),
                 train_active_origins=int((order[0].sum((1, 2)) > 0).sum()),
                 test_active_origins=int((order[1].sum((1, 2)) > 0).sum()),
                 train_same_grid_daily=float(order[0][np.arange(143), np.arange(143)].sum()),
                 daily_retained_rows={str(k): int(v) for k, v in data.groupby(data.start.dt.strftime('%Y-%m-%d')).size().items()},
                 price_fit_counts_by_hop=price_counts, recommended_driver_num=drivers,
                 train_daily_orders_per_driver=float(order[0].sum() / drivers))
    stats['before_time_repair'] = before_metrics
    stats['demand_metrics'] = {k: demand_metrics(v) for k, v in zip(('train', 'test'), order)}
    if city == 'chicago':
        stats['spatial_audit'] = chicago_spatial_audit(training)
    incompatible = any(v['region_steps_over_100'] > 0 for v in stats['demand_metrics'].values())
    readiness = ('NOT_SUITABLE_143_REGIONS_100_CANDIDATES' if incompatible
                 else 'DATA_FORMAT_ONLY_RUNTIME_NOT_VALIDATED')
    metadata = dict(schema='coopride_city143', city=city, shape=list(SHAPE),
                    source_file=str(csv_path.resolve()), source_sha256=sha256(csv_path),
                    train_dates=[month + '-01', month + '-20'], test_dates=[month + '-21', month + '-30'],
                    grid=dict(method='nearest regular hex center in local equirectangular km coordinates',
                              fit='training endpoints only, 0.5% and 99.5% axis quantiles',
                              bbox_lon_lat=bounds.tolist(), reference_latitude=float(np.rad2deg(np.arccos(scale[0] / 111.32))),
                              row_spacing_km=spacing, centers_lon_lat=(centers / scale).tolist(),
                              adjacency='touching hex cells; geometric graph hops 0..8, 100 beyond; not a road graph'),
                    statistics=stats, nyc_reference=reference,
                    temporal_model=(
                        'uniform expectation within [reported_time-7.5min, reported_time+7.5min); '
                        '15min-to-10min overlap/15; periodic time-of-day at midnight; '
                        'reported date retains split membership, no cross-date/split transfer; not recovered timestamps'
                        if city == 'chicago' else 'separate split-average days; observed start time floored to 10 minutes'),
                    training_readiness=readiness,
                    demand_model='fractional Poisson means; no scaling, rounding, random addition/deletion, or compression',
                    duration_model='existing simulator uses graph hops x 10 minutes, min one step; observed durations used for cleaning only',
                    price_model='training-only base/meter fare mean and population std by graph hop; pooled training fallback; Gaussian sampling in simulator',
                    supply_model='uniform over 143 cells, integer remainder with local RandomState(0); same fleet in train/test')
    if previous:
        metadata['previous_files'] = previous['files']
    output.mkdir(parents=True, exist_ok=replace_generated)
    for split, counts, suffix in [('train', order[0], ''), ('test', order[1], '_test')]:
        item = dict(order=counts, price=price.copy(), neighbor=neighbor.copy(), shape=SHAPE,
                    metadata=dict(schema=metadata['schema'], city=city, split=split,
                                  recommended_driver_num=drivers, training_readiness=readiness))
        path = output / (label + '_grid143' + suffix + '.pkl')
        temporary = path.with_suffix('.pkl.tmp')
        with temporary.open('xb') as stream:
            CityDataPickler(stream, protocol=4).dump(item)
        temporary.replace(path)
        metadata.setdefault('files', {})[split] = dict(name=path.name, sha256=sha256(path))
    temporary = output / 'metadata.json.tmp'
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(output / 'metadata.json')
    print(json.dumps(dict(city=city, training_readiness=readiness,
                          recommended_driver_num=drivers, demand_metrics=stats['demand_metrics']),
                     ensure_ascii=False), flush=True)


def check_data(city, folder):
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    centers = np.array(metadata['grid']['centers_lon_lat'])
    scale = np.array([111.32 * np.cos(np.deg2rad(metadata['grid']['reference_latitude'])), 111.32])
    touching = np.isclose(distance_matrix(centers * scale, centers * scale),
                          metadata['grid']['row_spacing_km'], rtol=1e-7, atol=1e-8)
    hops = shortest_path(touching.astype(float), directed=False, unweighted=True)
    expected_neighbor = np.where(hops <= 8, np.rint(hops), 100).astype(np.int32)
    items = {}
    for split, days in [('train', 20), ('test', 10)]:
        path = folder / metadata['files'][split]['name']
        if sha256(path) != metadata['files'][split]['sha256']:
            raise ValueError('Checksum mismatch: ' + str(path))
        with path.open('rb') as stream:
            item = pickle.load(stream)
        if (item['shape'] != SHAPE or item['order'].shape != (143, 143, 144)
                or item['price'].shape != (10, 2) or item['neighbor'].shape != (143, 143)
                or item['metadata']['city'] != city or item['metadata']['split'] != split
                or not np.isfinite(item['order']).all() or (item['order'] < 0).any()
                or not np.isfinite(item['price']).all() or (item['price'][:, 0] <= 0).any()
                or (item['price'][:, 1] < 0).any()
                or not np.array_equal(item['neighbor'], expected_neighbor)
                or item['order'][expected_neighbor == 100].any()
                or not np.isclose(item['order'].sum() * days, metadata['statistics'][split + '_rows'])):
            raise ValueError('Invalid city data: ' + str(path))
        items[split] = item
    if (not np.array_equal(items['train']['price'], items['test']['price'])
            or np.array_equal(items['train']['order'], items['test']['order'])):
        raise ValueError('Invalid train/test relationship')
    dates = metadata['statistics']['daily_retained_rows']
    for split, lo, hi in [('train', 1, 20), ('test', 21, 30)]:
        total = sum(v for k, v in dates.items() if lo <= int(k[-2:]) <= hi)
        if total != metadata['statistics'][split + '_rows']:
            raise ValueError('Date split totals mismatch')
    if len(dates) != 30 or any(k[:7] != metadata['train_dates'][0][:7] for k in dates):
        raise ValueError('Invalid September dates')
    if city == 'chicago' and 'training_readiness' in metadata:
        for split, item in items.items():
            current = demand_metrics(item['order'])
            for key, value in current.items():
                if not np.isclose(value, metadata['statistics']['demand_metrics'][split][key]):
                    raise ValueError('Demand diagnostics do not match the dataset')
            if current['zero_city_slots']:
                raise ValueError('Chicago temporal repair retained zero city slots')
    print(city + ': checksums, shapes, finite values, geographic neighbors, split totals and training prices OK; '
          + metadata.get('training_readiness', 'DATA_FORMAT_ONLY_RUNTIME_NOT_VALIDATED'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build unscaled, date-separated CoopRide city datasets; no RL execution')
    parser.add_argument('--city', choices=tuple(SPECS), required=True)
    parser.add_argument('--input_csv', type=Path)
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--check_only', action='store_true', help='Check generated dataset files without loading an environment')
    parser.add_argument('--replace_generated', action='store_true',
                        help='Repair existing Chicago files only after verifying source, spatial OD totals, geography and prices')
    parser.add_argument('--portable_pickle_only', action='store_true',
                        help='Rewrite only serialization and file hashes, preserving every dataset value')
    args = parser.parse_args()
    output = args.output_dir or ROOT / 'data' / args.city
    if args.portable_pickle_only:
        if args.check_only or args.replace_generated or args.input_csv is not None:
            parser.error('--portable_pickle_only cannot be combined with other processing modes')
        rewrite_portable_pickle(args.city, output)
    elif args.check_only:
        check_data(args.city, output)
    else:
        if args.input_csv is None:
            parser.error('--input_csv is required for dataset construction')
        prepare(args.city, args.input_csv, output, nyc_reference(), args.replace_generated)
