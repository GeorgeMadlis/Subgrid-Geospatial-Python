"""Diagnose LAS span omissions on the spent v5 areas without changing the search."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

from subgrid import linear_v4 as v4, linear_v5 as v5, moss_las_eval as las
from subgrid.corridor_data import load, save, sha
from subgrid.power_metrics import maps_for
from subgrid.power_losses import road_context, reference, angle
from subgrid.power_spans import runs


def three_points(lines, points):
    """Allow a different line at each of the three positions for an optimistic coverage check."""
    covered = np.zeros(points.size, bool)
    ids, _ = shapely.STRtree(lines).query(points.ravel(), predicate='dwithin', distance=40)
    covered[ids] = True
    return covered.reshape(points.shape).all(1)


def trace(it, endpoints, comparison):
    aid = it['aid']
    p, _, _ = maps_for(aid, False)
    lines = v5.extract_nms(p, it['valid'], it['transform'], keep_all=True)
    strict = [s['geom'] for s in lines if s['nfa_log10'] < 0]
    objects = load(las.OUT / 'objects' / f'{aid}_objects_epsg3301.geojson')['features']
    saved = [shape(f['geometry']) for f in objects if f['properties']['map'] == 'V5_LAS']
    if (len(saved) != len(strict) or
            not all(a.equals_exact(b, 1e-4) for a, b in zip(strict, saved))):
        raise ValueError(f'LAS objects differ in {aid}')
    candidates = load(comparison / f'{aid}.geojson')['features']
    union = [shape(f['geometry']) for f in candidates]
    mid = endpoints.mean(1)
    triples = shapely.points(np.stack((endpoints[:, 0], mid, endpoints[:, 1]), axis=1))
    # Coverage within 40 m of the actual vector geometries. No raster rounding.
    full = three_points([s['geom'] for s in lines], triples)
    lossy = three_points([s['geom'] for s in lines if s['nfa_log10'] < 8], triples)
    retained = three_points(strict, triples)
    if np.any((retained & ~lossy) | (lossy & ~full)):
        raise ValueError('Nested LAS sets have non-nested coverage')
    road_edges = reference(it)[-1]
    dist, _ = road_context(shapely.points(mid), angle(endpoints[:, 1]-endpoints[:, 0]), road_edges)
    cross = np.zeros(len(mid), bool)
    if len(road_edges):
        ix, _ = shapely.STRtree(shapely.linestrings(road_edges)).query(
            shapely.linestrings(endpoints), predicate='crosses')
        cross[ix] = True
    tree, crop = [v4.sample_raster(it['layers'][key], mid, it['transform']) for key in ('wc_tree', 'wc_crop')]
    cover = np.select([tree == 1, crop == 1], ['tree', 'crop'], 'other')
    return dict(pre_nfa=full, relaxed_las=lossy, strict_las=retained, union=three_points(union, triples),
                cover=cover, parallel_m=dist, road_cross=cross)


def run(root, out):
    with (root / 'paths' / 'spans.csv').open() as f:
        prev = [r for r in csv.DictReader(f) if r['split'] == 'test_v5']
    groups = list(runs(load(las.OUT / 'aois.json')['aois']))
    rows, totals = [], {}
    for it in v5.load_test_items():
        aid = it['aid']
        area_rows = [r for r in prev if r['aoi'] == aid]
        coords = np.vstack([np.stack((xy[:-1], xy[1:]), axis=1)
                            for a, _, xy in groups if a['aoi_id'] == aid])
        if not np.allclose([[float(r['x']), float(r['y'])] for r in area_rows],
                           coords.mean(1), atol=1e-6, rtol=0):
            raise ValueError('Different span order')
        audit = trace(it, coords, root / 'comparison')
        for i, r in enumerate(area_rows):
            if bool(int(r['all_points'])) != audit['strict_las'][i]:
                raise ValueError('Saved fragments disagree with extracted LAS coverage')
            if int(r['shortlist']):
                reason = 'selected'
            elif int(r['linked']):
                reason = 'ranking'
            elif audit['strict_las'][i]:
                reason = 'disconnected'
            elif audit['pre_nfa'][i]:
                reason = 'strict_nfa'
            else:
                reason = 'extraction'
            row = r | {k: v[i].item() for k, v in audit.items()} | {'outcome': reason}
            rows.append(row)
            prefix = '' if r['group'] == 'long' else r['group'] + '_'
            for key in ['pooled', aid, aid+'_'+r['way'], 'cover_'+row['cover'], 'cross_'+str(row['road_cross'])]:
                name = prefix + key
                totals.setdefault(name, Counter()).update([reason, 'n'])
                totals[name].update({k: int(row[k]) for k in ('pre_nfa','relaxed_las','strict_las','union')})
    if totals['pooled']['n'] != 213 or len(rows) != len(prev):
        raise ValueError('Incorrect v5 cohort')
    with (out / 'span_trace.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / 'span_trace.json', dict(counts=totals, source_sha256=sha(__file__)))
    for k, counts in totals.items():
        if 'pooled' in k or k in v5.TEST_IDS:
            print(k, dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.root / 'paths')
