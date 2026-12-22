"""Compare v5 Stage B with one extra road feature on the spent v5 areas.

Read existing maps only. Do not call linear_v5.test or change its outputs.
"""
from collections import Counter
import argparse
from pathlib import Path
from scipy import ndimage
import platform
import time

import numpy as np
import rasterio
import shapely
from shapely.geometry import mapping
from threadpoolctl import threadpool_limits

from subgrid import linear_v4 as v4, linear_v5 as v5, moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha

TEST = v5.OUT / 'test_pred'
REGISTRY = las.OUT / 'aois.json'
PRIMARY = 'v5_stageB_power@p0.5'


def maps_for(aid, development):
    if development:
        with np.load(v5.V4 / 'oof' / 'P_v4.npz') as data:
            pv4 = data[aid]

        def mean(head):
            planes = []
            for seed in range(3):
                with np.load(v5.OUT / 'oof' / f'UNET_{head}_s{seed}_{head}.npz') as data:
                    planes.append(data[aid])
            return np.mean(planes, axis=0)
        return mean('L'), pv4, mean('P')
    with np.load(TEST / 'v5_maps_used.npz') as data, np.load(TEST / 'HGB_P_v4.npz') as hgb:
        return data['LAS__' + aid], hgb[aid], data['POW__' + aid]


def road_map(it):
    folder = las.MOSS / it['aid']
    path = folder / 'moss_p10_max.tif'
    if sha(path) != load(folder / 'inference.json')['outputs'][path.name]:
        raise ValueError(f'Changed MOSS raster {path}')
    with rasterio.open(path) as src:
        if (src.crs.to_epsg() != 3301 or src.shape != it['shape']
                or not np.allclose(tuple(src.transform)[:6], it['transform'], atol=1e-6, rtol=0)):
            raise ValueError(f'Wrong MOSS grid {path}')
        arr = src.read(1, masked=True).filled(np.nan)
    if not np.isfinite(arr[it['valid']]).all() or np.nanmin(arr) < 0 or np.nanmax(arr) > 1:
        raise ValueError(f'Incomplete or out-of-range MOSS scores {path}')
    return arr


def road_score(line, arr, transform):
    # Match the earlier MOSS path ranking's 5 m spacing, including short segments.
    xy, _ = las.profile_points(line)
    profile = v4.sample_raster(arr, xy, transform)
    if not np.isfinite(profile).any():
        raise ValueError('No valid MOSS samples for a candidate')
    return float(np.nanmedian(profile))


def candidates(it, maps):
    las_p, pv4, power = maps
    if any(p.shape != it['shape'] for p in maps):
        raise ValueError('Map shape differs from AOI')
    args = it['valid'], it['transform']
    base = [s for s in v5.extract_nms(las_p, *args, keep_all=True) if s['nfa_log10'] < 8]
    extra = [s for p in (pv4, power) for s in v4.extract_lines(p, *args, keep_all=True)
             if s['nfa_log10'] < 8]
    return v5.dedupe_union(base, extra, it)


def dev_items():
    """Stream only the segment layers and labels. Do not load pixel-model feature cubes."""
    for entry in v4.cohort_dev(v5.DEV_COHORT)[1]:
        aid = entry['aoi_id']
        with np.load(v4.CACHE / f'{aid}.npz') as cache, np.load(v5.V4 / 'labels' / f'{aid}.npz') as labels:
            valid = cache['valid']
            yield dict(aid=aid, fold=int(entry['dev_fold']), valid=valid, shape=valid.shape,
                       transform=cache['transform'], yL=labels['y'],
                       layers={k: cache['L_'+k] for k in v4.SEG_LAYERS},
                       d={c: labels[f'd{c}'].astype('float32') for c in v4.ALL_CLASSES})


def table(items, development):
    rows, xs, areas = [], [], {}
    columns = None
    for it in items:
        aid = it['aid']
        maps = maps_for(aid, development)
        segs = candidates(it, maps)
        arr = road_map(it)
        names, x, records = v5.segment_table([it], [segs], [maps[0]],
                                             {'pP_v4': [maps[1]], 'pPOW': [maps[2]]}, extended=False)
        if columns is not None and columns != names:
            raise ValueError('Feature columns changed between AOIs')
        columns = names
        for r in records:
            r['road'] = road_score(segs[r['idx']]['geom'], arr, it['transform'])
        if not development:
            areas[aid] = segs
        xs.append(x)
        rows.extend(records)
        print(now(), aid, len(records), 'candidate rows', flush=True)
    return columns, np.vstack(xs), rows, areas


def predict(x, y, z):
    clf = v5.stage_b_clf().fit(x, y)
    return clf.predict_proba(z)[:, list(clf.classes_).index('power')]


def detections(it, segments):
    """Count valid detection samples by mapped class, including ignored and unmatched."""
    if not segments:
        return {}
    xy = np.vstack([shapely.get_coordinates(shapely.line_interpolate_point(
        s['geom'], np.arange(v4.RES / 2, s['geom'].length, v4.RES))) for s in segments])
    labels, valid = v4.sample_class(it, xy)
    return dict(Counter(v4.CLASSES.get(int(c), 'ignored' if c else 'none') for c in labels[valid]))


def aggregate(rows):
    # Pool counts, not ratios. Preserve undefined metrics for empty denominators.
    totals = Counter()
    for row in rows:
        totals.update(row)
    hit = totals['n_ref_power_hit']
    matched = totals['n_det_power']
    c = hit / totals['n_ref_power'] if totals['n_ref_power'] else None
    k = matched / totals['n_det'] if totals['n_det'] else None
    f = None if c is None or k is None else (2*c*k/(c+k) if c+k else 0.)
    return dict(totals, C=c, K=k, F=f,
                unmatched_km_km2=(totals['n_det']-matched)*v4.RES/1000/totals['area_km2'],
                C_hv=totals['hit_hv']/totals['n_hv'] if totals['n_hv'] else None,
                C_mv=totals['hit_mv']/totals['n_mv'] if totals['n_mv'] else None)


def hits(it, segs, refs):
    grid = v4.rasterise_lines([s['geom'] for s in segs], it)
    d = ndimage.distance_transform_edt(~grid)*v4.RES if grid.any() else np.full(grid.shape, np.inf)
    return {i: d[tuple(refs[i].T)] <= v4.TOL[i] for i in (1, 2)}


def score(items, areas, rows, key, saved):
    scores = {(r['aid'], r['idx']): r[key] for r in rows}
    refs = [v4.ref_samples(it) for it in items]
    outputs = [[s for i, s in enumerate(areas[it['aid']]) if scores.get((it['aid'], i), 0) >= .5]
               for it in items]
    metrics = v4.line_eval(items, outputs, refs)
    counts, matched = {}, {}
    for it, segs, ref in zip(items, outputs, refs):
        aid = it['aid']
        per = metrics['per_aoi'][aid]
        if key == 'baseline':
            frozen = load(v5.OUT / 'test_segments' / f'{aid}_epsg3301.geojson')['features']
            geoms = [f['geometry']['coordinates'] for f in frozen if f['properties']['output'] == PRIMARY]
            if (per != saved['per_aoi'][aid] or len(geoms) != len(segs)
                    or any(not np.array_equal(g, s['geom'].coords) for g, s in zip(geoms, segs))):
                raise ValueError(f'Baseline differs from frozen counts or geometry for {aid}')
        mask = hits(it, segs, ref)
        matched[aid] = mask
        counts[aid] = {k: per[k] for k in ('n_ref_power', 'n_ref_power_hit', 'n_det', 'n_det_power')}
        counts[aid].update(n_hv=len(mask[1]), hit_hv=int(mask[1].sum()), n_mv=len(mask[2]),
                           hit_mv=int(mask[2].sum()), area_km2=it['valid'].size * (v4.RES/1000)**2)
    result = {aid: aggregate([c]) for aid, c in counts.items()}
    result['pooled'] = aggregate(counts.values())
    for aid in counts:
        result['without_' + aid] = aggregate(c for a, c in counts.items() if a != aid)
    if any(abs(result['pooled'][k] - metrics[m]) > 1e-12
           for k, m in [('C', 'completeness_power'), ('K', 'correctness_power'), ('F', 'f_power')]):
        raise ValueError('Pooled counts differ from the v5 scorer')
    return result, matched


def changes(out, items, areas, rows, base, moss):
    index = {(r['aid'], r['idx']): r for r in rows}
    diff = {}
    for it in items:
        aid = it['aid']
        groups = {'removed': [], 'added': [], 'kept': []}
        features = []
        for i, seg in enumerate(areas[aid]):
            r = index.get((aid, i))
            if r:
                before, after = r['baseline'] >= .5, r['moss'] >= .5
                if before or after:
                    groups['kept' if before and after else ('removed' if before else 'added')].append(seg)
            features.append({'type': 'Feature', 'geometry': mapping(seg['geom']),
                             'properties': r or {'idx': i, 'y': None}})
        save(out / (aid + '.geojson'), {'type': 'FeatureCollection', 'features': features})
        diff[aid] = {name: detections(it, segs) for name, segs in groups.items()}
        for i, name in [(1, 'hv'), (2, 'mv')]:
            b, m = base[aid][i], moss[aid][i]
            diff[aid][name] = {'lost': int((b & ~m).sum()), 'gained': int((~b & m).sum())}
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    frozen = load(v5.OUT / 'results_test_v5.json')
    protocol = load(v5.OUT / 'protocol_v5.json')
    if (protocol != load(las.ROOT / 'tasks' / 'linear-v5-protocol.json') or protocol != frozen['protocol']
            or protocol['stage_b']['power_threshold'] != .5
            or sha(REGISTRY) != '20942bc1090b09593088d075d283bde29c884dae454223c5a2ad7296123fd9fd'):
        raise ValueError('Unexpected protocol or AOIs')
    spent = v5.load_test_items()
    if len(v4.cohort_dev(v5.DEV_COHORT)[1]) != 29 or [x['aid'] for x in spent] != protocol['test_aois']:
        raise ValueError('Unexpected v5 split')
    names, x, train, _ = table(dev_items(), True)
    cols, z, rows, areas = table(spent, False)
    if (names != cols or len(train) != frozen['stage_b']['n_dev_segments']
            or len(rows) != frozen['stage_b']['n_test_segments']):
        raise ValueError('Stage B inputs differ')
    y = np.array([r['y'] for r in train])
    results = {}
    with threadpool_limits(limits=1):
        for r, p in zip(rows, predict(x, y, z)):
            r['baseline'] = float(p)
        results['baseline'], base = score(spent, areas, rows, 'baseline', frozen['lines'][PRIMARY])
        print('Frozen counts and geometry reproduced', results['baseline']['pooled'], flush=True)
        for r, p in zip(rows, predict(np.column_stack((x, [r['road'] for r in train])), y,
                                      np.column_stack((z, [r['road'] for r in rows])))):
            r['moss'] = float(p)
        results['moss'], moss = score(spent, areas, rows, 'moss', None)
    results['changes'] = changes(out, spent, areas, rows, base, moss)
    results.update(columns=names, n_dev=len(train), n_spent=len(rows), python=platform.python_version(),
                   revision=commit(), registry_sha256=sha(REGISTRY), frozen_sha256=sha(v5.OUT / 'results_test_v5.json'),
                   source_sha256=sha(__file__), completed=now(), elapsed_s=round(time.monotonic()-start, 2))
    save(out / 'metrics.json', results)
    print('MOSS', results['moss']['pooled'], 'seconds', results['elapsed_s'])


if __name__ == '__main__':
    main()
