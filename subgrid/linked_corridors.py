"""Join cached LAS fragments using geometry alone, then test for regularly spaced radar peaks.

Run with python -m subgrid.linked_corridors. See tasks/Linked-Corridor-Towers.md.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, mapping, shape

from subgrid import moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.linear_v4 import _end_dir

OUT = las.OUT / 'linked'
BANDS = {'narrow': np.arange(250, 331, 10), 'original': las.COMB_PERIODS_M}
N_SPANS = 10
JUNCTION_M = 15.0


def _pairs(lines, limit):
    """Match the previous junction criterion first, then test both ends against each bridge."""
    xy = np.array([ln.coords[i] for ln in lines for i in (0, -1)])
    local = [_end_dir(ln, start) for ln in lines for start in (True, False)]
    long = [_end_dir(ln, start, back=150) for ln in lines for start in (True, False)]
    for a, b in cKDTree(xy).query_pairs(limit):
        if a // 2 == b // 2:
            continue
        gap = xy[b] - xy[a]
        distance = np.linalg.norm(gap)
        if distance <= JUNCTION_M:
            alignment = local[a] @ -local[b]
            if alignment >= np.cos(np.radians(25)):
                yield 0, -alignment, a, b
        else:
            along = min(long[a] @ gap, -long[b] @ gap)
            if along >= distance * np.cos(np.radians(15)) and distance**2 - along**2 <= 40**2:
                yield 1, distance, a, b


def paths(lines, limit):
    """Return non-branching paths. End 2*i starts line i, end 2*i+1 finishes it."""
    if not lines:
        return
    parent = list(range(len(lines)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    mate = {}
    if limit:
        for _, _, a, b in sorted(_pairs(lines, limit)):
            if a in mate or b in mate:
                continue
            ra, rb = root(a // 2), root(b // 2)
            if ra != rb:  # no cycles
                parent[ra] = rb
                mate[a], mate[b] = b, a

    used = set()
    for start in range(2 * len(lines)):
        if start in mate or start // 2 in used:
            continue
        parts, ids, gaps = [], [], []
        end = start
        while end is not None:
            i = end // 2
            used.add(i)
            ids.append(i)
            coords = np.asarray(lines[i].coords)
            if end % 2:
                coords = coords[::-1]
            if parts:
                gaps.append(float(np.linalg.norm(coords[0] - parts[-1][-1])))
            parts.append(coords)
            end = mate.get(end ^ 1)
        # Keep the original arc length and sample S1 on real ground across the gaps.
        line = shapely.remove_repeated_points(LineString(np.vstack(parts)))
        yield line, {'fragments': ids, 'gaps_m': gaps, 'length_m': line.length,
                     'extent_m': float(np.linalg.norm(parts[-1][-1] - parts[0][0])),
                     'observed_fraction': 1 - sum(gaps) / line.length}


def eligible(path, span_m):
    return (path['extent_m'] >= N_SPANS * span_m and
            path['extent_m'] >= 0.95 * path['length_m'] and path['observed_fraction'] >= 0.5)


def candidates(features, split, span_m):
    """No map labels, support locations or radar scores enter the joins or selection."""
    maps = ['MOSS_max', 'MOSS_mean']
    if split != 'test_se':
        maps.append('V5_LAS')
    limits = {'single': 0, 'junction': JUNCTION_M, 'gap3': 3 * span_m, 'gap6': 6 * span_m}
    ledger, selected = [], []
    for detector in maps:
        lines = [shape(f['geometry']) for f in features if f['properties']['map'] == detector]
        for rule, limit in limits.items():
            group = {'map': detector, 'rule': rule}
            n_paths = n_long = 0
            for line, attrs in paths(lines, limit):
                n_paths += 1
                if eligible(attrs, span_m):
                    selected.append((line, group | attrs))
                    n_long += 1
            ledger.append(group | {'input': len(lines), 'paths': n_paths, 'long': n_long})
    return ledger, selected


def hv_runs(spans, line=None, valid=None):
    """Indices of consecutive in-bounds OSM spans in way order, optionally near one path."""
    run = []
    for i, span in enumerate(spans):
        if span['vcls'] != 'hv' or (valid is not None and not valid[i]):
            continue
        if line is not None:
            xyz = shapely.points([span['a'], span['mid'], span['b']])
            if np.any(shapely.distance(line, xyz) > 40):
                continue
        if run:
            prev = spans[run[-1]]
            if prev['way'] != span['way'] or prev['nodes'][1] != span['nodes'][0]:
                yield run
                run = []
        run.append(i)
    if run:
        yield run


def paired(run, spans, tower):
    """Reference-only comparison, never used to place the comb."""
    ends = np.asarray(tower['vv_span_ends'], dtype=float)[run]
    mid = np.asarray(tower['vv_span_mid'], dtype=float)[run]
    delta = (ends - mid)[np.isfinite(ends) & np.isfinite(mid)]
    return {'way': spans[run[0]]['way'], 'spans': len(run), 'valid': len(delta),
            'mean_db': float(delta.mean()) if len(delta) else None,
            'p': float(stats.wilcoxon(delta, alternative='greater').pvalue)
            if len(delta) >= N_SPANS and np.any(delta) else None}


def scan(line, s1):
    """Scan all positions, with no reference support locations or class as arguments."""
    pts, normals = las.profile_points(line)
    seed = int.from_bytes(hashlib.sha256(line.wkb).digest()[:4], 'little')
    result, excess = {'seed': seed}, {}
    for pol in ('vv', 'vh'):
        profile = las.profile_excess(s1[pol + '_mean'], s1['transform'], pts, normals)
        if profile is None:
            raise ValueError(f'No usable {pol} profile')
        _, excess[pol], valid = profile
        result[pol + '_coverage'] = float(valid.mean())
    excess['both'] = 0.5 * (excess['vv'] + excess['vh'])
    for band, periods in BANDS.items():
        for pol, values in excess.items():
            z, p, period, k = las.comb_test(values, np.random.default_rng(seed), periods)
            result[f'{band}_{pol}'] = {'p': p, 'z': z, 'period_m': period, 'teeth': k}
    return result


def process(a, span_m):
    aid = a['aoi_id']
    objects = las.OUT / 'objects' / f'{aid}_objects_epsg3301.geojson'
    s1 = las.OUT / 's1' / f'{aid}.npz'
    digest = sha(s1)
    if a['crs'] != 'EPSG:3301' or digest != load(s1.with_name(aid + '_manifest.json'))['sha256']:
        raise ValueError(f'Check CRS and radar stack for {aid}')
    inputs = {'objects': sha(objects), 's1': digest,
              'osm': sha(Path(a['dir']) / 'osm' / 'overpass_power.json'),
              'labels': sha(Path(a['labels']) / (aid + '.npz'))}
    ledger, selected = candidates(load(objects)['features'], a['split'], span_m)
    item = las.load_item(a)
    sups, spans = las.osm_supports(item)
    tower = las.tower_check(item, sups, spans)
    valid = None
    if tower and spans:
        valid = np.isfinite(tower['vv_span_ends']) & np.isfinite(tower['vv_span_mid'])
    scans = {}

    def cached(line):
        if line.wkb not in scans:
            scans[line.wkb] = scan(line, item['s1'])
        return scans[line.wkb]

    features = []
    for line, attrs in selected:
        # Count matched spans on a single way, never stitching together parallel lines.
        matches = list(hv_runs(spans, line))
        attrs['max_hv_spans'] = max(map(len, matches), default=0)
        attrs['paired'] = [paired(run, spans, tower) for run in matches if len(run) >= N_SPANS]
        attrs['reference'] = las.seg_truth({'geom': line}, item)
        attrs.update(cached(line))
        features.append({'type': 'Feature', 'geometry': mapping(line), 'properties': attrs})

    controls = []
    for run in hv_runs(spans, valid=valid):
        if len(run) < N_SPANS:
            continue
        line = LineString([spans[run[0]]['a']] + [spans[i]['b'] for i in run])
        controls.append(paired(run, spans, tower) | {'length_m': line.length} | cached(line))
    save(OUT / f'{aid}_epsg3301.geojson', las.jsonable({'type': 'FeatureCollection', 'features': features}))
    return {'aoi': aid, 'split': a['split'], 'inputs_sha256': inputs, 'counts': ledger,
            'candidates': [f['properties'] for f in features], 'controls': controls}, tower


def summary(areas):
    counts, candidates = {}, {}
    for area in areas:
        for record in area['counts']:
            key = '|'.join([record['map'], area['split'], record['rule']])
            counts.setdefault(key, Counter()).update({k: record[k] for k in ('input', 'paths', 'long')})
            candidates.setdefault(key, [])
        for row in area['candidates']:
            key = '|'.join([row['map'], area['split'], row['rule']])
            candidates[key].append(row)
    result = {}
    for key, rows in candidates.items():
        assert counts[key]['long'] == len(rows)
        result[key] = dict(counts[key]) | {
            'linked': sum(len(r['fragments']) > 1 for r in rows),
            'bridged': sum(any(g > JUNCTION_M for g in r['gaps_m']) for r in rows),
            'reference': dict(Counter(r['reference'] for r in rows)),
            'hv_ge10': sum(r['max_hv_spans'] >= N_SPANS for r in rows),
            'hits': {f'{band}_{pol}': dict(Counter(r['reference'] for r in rows
                                                   if r[f'{band}_{pol}']['p'] < 0.05))
                     for band in BANDS for pol in ('vv', 'vh', 'both')}}
    return result


def main():
    start = time.monotonic()
    registry = las.OUT / 'aois.json'
    aois = load(registry)['aois']
    if (Counter(a['split'] for a in aois) != {'dev': 29, 'test_se': 10, 'test_v5': 4}
            or len({a['aoi_id'] for a in aois}) != len(aois)):
        raise ValueError('Expected the 43 distinct areas in the all-AOI registry')
    spans = [s for a in aois if a['split'] == 'dev' for s in las.osm_supports(a)[1]]
    span_m = las.spacing_summary(spans)['hv']['mean_m']
    out = {'created_utc': now(), 'source_commit': commit(), 'registry_sha256': sha(registry),
           'span_m': span_m, 'min_extent_m': N_SPANS * span_m, 'draws': las.COMB_PERMS,
           'bands_m': {k: v.tolist() for k, v in BANDS.items()}}
    areas, towers = [], []
    for a in aois:
        area, tower = process(a, span_m)
        areas.append(area)
        if tower:
            towers.append(tower)
        print(a['aoi_id'], len(area['candidates']), 'across variants,', len(area['controls']),
              'mapped controls', flush=True)
    out.update(areas=areas, summary=summary(areas), mapped=las.line_cumulative(towers),
               runtime_s=time.monotonic() - start)
    save(OUT / 'results.json', las.jsonable(out))
    for k, v in out['summary'].items():
        if v['long']:
            print(k, v['long'], v['reference'], '>=10 HV:', v['hv_ge10'], 'hits:', v['hits']['narrow_vv'])
    print('Mapped VV:', out['mapped']['vv_hv']['lines_ge_10_spans'])


if __name__ == '__main__':
    main()
