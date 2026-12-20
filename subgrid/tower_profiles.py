"""Local-only preparation of the mapped-route placement and orbit diagnostics."""
from collections import defaultdict
from pathlib import Path
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d
import shapely
from shapely.geometry import LineString, shape

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_data import load, save, sha, commit
from subgrid.tower_worker import OUT

OFFSETS = np.arange(-30, 31, 5)
STEP = las.S1_STEP
TRIM = 100
PASSES = ('asc', 'desc')


def identifiers(way):
    tags = way.get('tags', {})
    keys = {('way', way['id'])}
    for key in ('ref', 'name'):
        for value in tags.get(key, '').split(';'):
            if value.strip():
                keys.add((key, value.strip().casefold()))
    return keys


def split_routes(areas):
    """Keep earlier test routes intact. Purge overlapping identifiers from development."""
    controls = load(lc.OUT / 'spacing_diagnostic.json')
    towers = {t['aoi']: t for t in load(las.OUT / 'towers.json')['towers']}
    blocked = set()
    routes, spans = [], []
    for a in areas:
        aid = a['aoi_id']
        t = towers[aid]
        objects = load(Path(a['dir']) / 'osm' / 'overpass_power.json')['elements']
        ways = {o['id']: identifiers(o) for o in objects if o['type'] == 'way'}
        s = las.osm_supports(a)[1]
        if [x['way'] for x in s] != t['span_way']:
            raise ValueError(f'OSM ordering differs in {aid}')
        valid = np.isfinite(np.asarray([t.get('vv_span_ends', []), t.get('vv_span_mid', [])], float)).all(0)
        for group in lc.hv_runs(s, valid=valid):
            way = s[group[0]]['way']
            ids = ways[way] | {('node', node) for i in group for node in s[i]['nodes']}
            if a['split'] == 'dev':
                spans.extend((ids, s[i]) for i in group)
            if len(group) < lc.N_SPANS:
                continue
            if a['split'] != 'dev':
                blocked.update(ids)
            routes.append((aid, way, ids, [s[group[0]]['a']] + [s[i]['b'] for i in group]))
    expected = sorted((x['aoi'], x['way'], x['spans']) for x in controls)
    if sorted((a, w, len(x)-1) for a, w, _, x in routes) != expected:
        raise ValueError('Mapped controls changed since the linked run')
    groups = {a['aoi_id']: a['split'] for a in areas}
    keep, excluded = defaultdict(list), []
    for aid, way, ids, xy in routes:
        if groups[aid] == 'dev' and not ids.isdisjoint(blocked):
            excluded.append({'aoi': aid, 'way': way, 'overlap': sorted(ids & blocked)})
        else:
            keep[aid].append((way, np.array(xy)))
    gaps = {tuple(sorted(s['nodes'])): s['m'] for ids, s in spans
            if ids.isdisjoint(blocked) and 100 <= s['m'] <= 500}
    return keep, excluded, list(gaps.values())


def spacing(gaps):
    b = np.rint(np.array(gaps) / STEP).astype(int)
    mass = gaussian_filter1d(np.bincount(b, minlength=101).astype(float), 20 / STEP, mode='constant')
    mass[:20] = 0
    if not mass.sum():
        raise ValueError('No eligible development gaps')
    return (mass / mass.sum()).tolist()


def east(normal):
    return normal * np.where(normal[:, :1] < 0, -1, 1)


def paired_offsets(coords, arr, t):
    """Shift the same three locations together along each span's east-facing normal."""
    a, b = coords[:-1], coords[1:]
    v = b - a
    normal = east(np.column_stack([-v[:, 1], v[:, 0]]) / np.linalg.norm(v, axis=1)[:, None])
    shifts = normal[None, :, :] * OFFSETS[:, None, None]
    def discs(xy):
        pts = (xy[None] + shifts).reshape(-1, 2)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'All-NaN slice encountered')
            return las.db(las.disc_max(arr, t, pts)).reshape(len(OFFSETS), -1)
    excess = 0.5 * (discs(a) + discs(b)) - discs((a + b) / 2)
    good = np.isfinite(excess).all(0)
    if not good.any():
        raise ValueError('No common support across shifts')
    return {'spans': int(good.sum()), 'delta_db': excess[:, good].mean(1).tolist()}


def load_radar(aid):
    path = las.OUT / 's1' / f'{aid}.npz'
    digest = sha(path)
    if digest != load(las.OUT / 's1' / f'{aid}_manifest.json')['sha256']:
        raise ValueError('Radar checksum mismatch for ' + aid)
    with np.load(path) as z:
        return {key: z[key] for key in ('transform', 'vv_mean', 'vv_mean_asc', 'vv_mean_desc')}, digest


def profiles(line, s1, offsets):
    pts, normals = las.profile_points(line)
    x = np.arange(len(pts)) * STEP + STEP/2
    keep = (x >= TRIM) & (x < line.length - TRIM)
    out = {}
    for key, shift in offsets.items():
        name = 'vv_mean' if key == 'vv' else 'vv_mean_' + key.split('_')[0]
        profile = las.profile_excess(s1[name], s1['transform'], pts + east(normals)*shift, normals)
        if profile is None or not profile[2][keep].all():
            raise ValueError('Incomplete route profile')
        out[key] = profile[1][keep].astype(float)
    return pts[keep], out


def weights(excess):
    evidence = np.exp(np.clip(excess, -2, 2))
    return (evidence / evidence.mean()).tolist()


def main():
    areas = load(las.OUT / 'aois.json')['aois']
    routes, excluded, gaps = split_routes(areas)
    mass = spacing(gaps)
    info = {'commit': commit(), 'registry_sha256': sha(las.OUT / 'aois.json'), 'excluded': excluded,
            'radar_sha256': {}, 'spacing_n': len(gaps), 'gaps': gaps, 'offsets_m': OFFSETS.tolist(),
            'paired': [], 'routes': []}
    by_aoi = defaultdict(list)
    for a in areas:
        aid = a['aoi_id']
        if aid not in routes and a['split'] != 'test_v5':
            continue
        s1, digest = load_radar(aid)
        info['radar_sha256'][aid] = digest
        for way, coords in routes[aid]:
            line = LineString(coords).simplify(20)
            along = shapely.line_locate_point(line, shapely.points(coords[1:-1]))
            refs = coords[1:-1][(along >= TRIM) & (along < line.length - TRIM)]
            meta = {'aoi': aid, 'split': a['split'], 'way': way}
            info['paired'].append(meta | {p: paired_offsets(coords, s1['vv_mean_' + p], s1['transform'])
                                           for p in PASSES})
            by_aoi[aid].append((meta, line, refs.tolist()))
        if a['split'] == 'test_v5':
            for f in load(lc.OUT / f'{aid}_epsg3301.geojson')['features']:
                p = f['properties']
                if (p['map'], p['rule'], p['reference']) == ('V5_LAS', 'gap3', 'road'):
                    by_aoi[aid].append(({'aoi': aid, 'split': 'road', 'way': None}, shape(f['geometry']), []))
    shifts = {'vv': 0, 'asc': 0, 'desc': 0}
    for direction in PASSES:
        dev = [r[direction]['delta_db'] for r in info['paired'] if r['split'] == 'dev']
        shifts[direction + '_shift'] = int(OFFSETS[np.mean(dev, axis=0).argmax()])
    info['shifts'] = shifts
    # Raw maps, references and predictions stay on the MacBook. The numerical worker
    # receives anonymous profile IDs and relative weights, without ground coordinates.
    job = {'mass': mass, 'profiles': {}}
    for aid, group in by_aoi.items():
        s1, _ = load_radar(aid)
        for meta, line, refs in group:
            pts, values = profiles(line, s1, shifts)
            rid = str(len(info['routes']))
            info['routes'].append(meta | {'id': rid, 'xy': pts.tolist(), 'refs': refs,
                                          'km': len(pts) * STEP / 1000})
            for tag, v in values.items():
                job['profiles'][rid + '_' + tag] = weights(v)
    save(OUT / 'inputs.json', info)
    save(OUT / 'job.json', job)
    print('purged', excluded, 'training gaps', len(gaps), 'shifts', shifts)
    for split in ('dev', 'test_se', 'test_v5', 'road'):
        group = [r for r in info['routes'] if r['split'] == split]
        print(split, len(group), sum(len(r['refs']) for r in group), 'supports', sum(r['km'] for r in group), 'km')


if __name__ == '__main__':
    main()
