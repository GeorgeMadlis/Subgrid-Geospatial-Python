"""Compare cached mean and p90 VV on the original supplied routes at development cutoffs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

from subgrid.tower_worker import SSH, PYTHON

WORKER = Path(__file__).with_name('power_profile_worker.py')


def batch(profiles, host):
    """Exchange anonymous dB arrays only. Time process start, SSH and both transfers."""
    source = WORKER.read_text()
    if host == 'mini':
        command = SSH + ['nice -n 10 ' + PYTHON + ' -B -c ' + shlex.quote(source)]
    elif host == 'local':
        command = [sys.executable, '-B', '-c', source]
    else:
        raise ValueError('Unknown worker host')
    data = json.dumps(profiles, allow_nan=False, separators=(',', ':')).encode()
    start = time.monotonic()
    proc = subprocess.run(command, input=data, capture_output=True, timeout=90, check=True)
    elapsed = time.monotonic() - start
    values = json.loads(proc.stdout)
    if values.keys() != profiles.keys():
        raise ValueError('Worker returned different profile identifiers')
    for key, arr in values.items():
        if len(arr) != len(profiles[key]) or not all(math.isfinite(v) for v in arr):
            raise ValueError('Worker returned invalid profile data')
    return values, {'host': host, 'seconds': elapsed, 'input_bytes': len(data),
                    'output_bytes': len(proc.stdout), 'worker_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'input_sha256': hashlib.sha256(data).hexdigest(),
                    'output_sha256': hashlib.sha256(proc.stdout).hexdigest()}


def benchmark(path):
    # Approximate the two sets of 32 profiles, keeping measurements and positions local.
    job = {str(i): [-11+math.sin(j/11+i) + math.cos(j/5) for j in range(1000)] for i in range(64)}
    times = {'local': [], 'mini': []}
    for first in ('local', 'mini', 'local'):
        outputs = {}
        for host in (first, 'mini' if first == 'local' else 'local'):
            outputs[host], log = batch(job, host)
            times[host].append(log)
        if outputs['local'] != outputs['mini']:
            raise ValueError('Different medians on synthetic profiles')
    medians = {k: statistics.median(x['seconds'] for x in v) for k, v in times.items()}
    result = dict(times=times, medians=medians, selected=min(medians, key=medians.get))
    with path.open('x') as f:
        json.dump(result, f, indent=2)
    print(medians, result['selected'])


def prepare(info):
    """Sample the original untrimmed profiles. Keep route geometry on the MacBook."""
    import numpy as np
    from shapely.geometry import LineString, shape
    from subgrid import linked_corridors as lc, moss_las_eval as las, tower_profiles as tp
    from subgrid.corridor_data import load, sha

    routes = info['routes']
    known, _, _ = tp.split_routes(load(las.OUT / 'aois.json')['aois'])
    profiles, trim = {}, {}
    for aid, expected in info['radar_sha256'].items():
        path = las.OUT / 's1' / (aid + '.npz')
        manifest = load(path.with_name(aid + '_manifest.json'))
        if (sha(path) != expected or manifest['sha256'] != expected
                or manifest['date_range'] != '2025-06-01/2025-08-31'):
            raise ValueError(f'Unexpected radar data for {aid}')
        group = [(way, LineString(coords).simplify(20)) for way, coords in known[aid]]
        if aid.startswith('test_v5_'):
            for feat in load(lc.OUT / (aid + '_epsg3301.geojson'))['features']:
                p = feat['properties']
                if (p['map'], p['rule'], p['reference']) == ('V5_LAS', 'gap3', 'road'):
                    group.append((None, shape(feat['geometry'])))
        rows = [r for r in routes if r['aoi'] == aid]
        with np.load(path) as cache:
            transform = cache['transform']
            maps = {tag: cache['vv_' + tag] for tag in ('mean', 'p90')}
        for row, (way, line) in zip(rows, group, strict=True):
            pts, normals = las.profile_points(line)
            d = (np.arange(len(pts)) + .5) * tp.STEP
            keep = (d >= tp.TRIM) & (d < line.length-tp.TRIM)
            if row['way'] != way or not np.array_equal(pts[keep], row['xy']):
                raise ValueError('Different route sampling')
            trim[row['id']] = keep
            for tag, arr in maps.items():
                samples = [las._s1_sample(arr, transform, pts + normals*offset) for offset in (-10,-5,0,5,10)]
                values = las.db(np.fmax.reduce(samples))
                valid = np.isfinite(values)
                if valid.sum() < 10 or not valid[keep].all():
                    raise ValueError(f'Incomplete {aid} {tag} profile')
                profiles[row['id']+'_'+tag] = np.where(valid, values, np.nanmedian(values)).tolist()
    if len(profiles) != 64:
        raise ValueError('Expected paired VV profiles for 32 routes')
    return profiles, trim


def score(out, host):
    import numpy as np
    from scipy import ndimage
    from subgrid import tower_placement as placement, tower_profiles as tp
    from subgrid.corridor_data import load, now, save, sha

    out.mkdir(parents=True, exist_ok=False)
    info = load(tp.OUT / 'inputs.json')
    previous = load(tp.OUT / 'metrics.json')
    if sha(tp.OUT / 'inputs.json') != previous['inputs_sha256']:
        raise ValueError('Original input digest changed')
    routes = info['routes']
    profiles, trim = prepare(info)
    bg, log = batch(profiles, host)
    log.update(n_profiles=len(bg), n_samples=sum(map(len, bg.values())), inputs_sha256=previous['inputs_sha256'])
    save(out / 'worker.json', log)
    earlier = load(tp.OUT / 'job.json')['profiles']
    scores = {'mean': {}, 'p90': {}}
    for key, arr in profiles.items():
        rid, tag = key.split('_')
        values = np.asarray(arr, dtype=np.float32)
        if not np.array_equal(bg[key], ndimage.median_filter(values, size=41, mode='nearest')):
            raise ValueError('Profile background mismatch')
        excess = values - np.asarray(bg[key], dtype=np.float32)
        weights = tp.weights(excess[trim[rid]].astype(float))
        if tag == 'mean' and weights != earlier[rid+'_vv']:
            raise ValueError(f'Mean VV replay changed on route {rid}')
        scores[tag][rid] = weights

    def calls(tag, row):
        return list(placement.matched(placement.peaks(scores[tag][row['id']]), row))

    dev = [r for r in routes if r['split'] == 'dev']
    dev_km = sum(r['km'] for r in dev)
    cuts = {tag: placement.operating_point([c for r in dev for c in calls(tag, r)], dev_km) for tag in scores}
    save(out / 'thresholds.json', dict(created=now(), dev_km=dev_km, thresholds=cuts,
                                       development_ids=[r['id'] for r in dev]))
    results, matched_sets = {}, {}
    for tag in scores:
        cut = cuts[tag]
        peaks = {r['id']: calls(tag, r) for r in routes}

        def summary(rows):
            return placement.report([c for r in rows for c in peaks[r['id']]], sum(r['km'] for r in rows),
                                    sum(len(r['refs']) for r in rows), cut, 1)

        transfer = [r for r in routes if r['split'] in placement.TRANSFER]
        grouped = {s: summary([r for r in routes if r['split'] == s])
                   for s in ('dev', 'test_se', 'test_v5', 'road')}
        grouped['transfer'] = summary(transfer)
        grouped['by_area'] = {a: summary([r for r in transfer if r['aoi'] == a])
                              for a in sorted({r['aoi'] for r in transfer})}
        grouped['without_03'] = summary([r for r in transfer if r['aoi'] != 'test_v5_03'])
        if grouped['dev']['false_per_km'] > 1:
            raise ValueError('Development budget exceeded')
        if tag == 'mean':
            for key, value in grouped.items():
                if key != 'without_03' and value != previous['methods']['radar_vv'][key]:
                    raise ValueError(f'Different mean VV result for {key}')
        results[tag] = grouped
        matched_sets[tag] = {(r['id'], j) for r in transfer for s, _, j in peaks[r['id']]
                             if s >= cut and j is not None}
        save(out / f'{tag}_peaks.json', {key: [[s, i, int(j) if j is not None else None] for s,i,j in rows]
                                         for key, rows in peaks.items()})
    mean, high = matched_sets['mean'], matched_sets['p90']
    results.update(shared=len(mean & high), mean_only=len(mean-high), p90_only=len(high-mean),
                   source_sha256=sha(__file__), worker=log, completed=now())
    save(out / 'results.json', results)
    print(cuts)
    for tag in scores:
        print(tag, results[tag]['transfer'], 'road calls/km', results[tag]['road']['false_per_km'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['benchmark', 'score'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--host', choices=['local', 'mini'], default='local')
    args = parser.parse_args()
    if args.action == 'benchmark':
        benchmark(args.root / 'benchmark.json')
    else:
        score(args.root / 'radar', args.host)
