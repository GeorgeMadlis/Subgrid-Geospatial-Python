"""Report retained span runs and a fixed-budget MOSS re-ranking of the v5 LAS paths."""
from collections import Counter
import math

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, shape, mapping
from sklearn.metrics import average_precision_score, roc_auc_score

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_data import load, save
from subgrid.linear_v4 import sample_raster
from subgrid.tower_worker import OUT
from subgrid.tower_profiles import split_routes


def hits(line, coords):
    """Both supports and midpoint must be near this same geometry."""
    blocks = np.stack((coords[:-1], (coords[:-1]+coords[1:])/2, coords[1:]))
    return (shapely.distance(line, shapely.points(blocks)) <= 40).all(axis=0)


def longest(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return int(max(boundaries[1::2] - boundaries[::2], default=0))


def review(rows):
    n = math.ceil(len(rows) / 10)
    for name in ('length', 'moss'):
        order = sorted(range(len(rows)), key=lambda k: -rows[k][name])
        for rank, i in enumerate(order, 1):
            rows[i][name + '_rank'] = rank
            rows[i][name + '_review'] = rank <= n


def span_coverage(coords, lines, linked, rows):
    """Count each span once across paths. Keep ranks fixed for the bridge check."""
    n = len(coords) - 1

    def masks(geometries):
        return np.asarray([hits(line, coords) for line in geometries], bool).reshape(-1, n)

    before = masks(lines)
    full = masks(ln for ln, _ in linked)
    # The same path may still cover a span using several original fragments.
    bare = masks(MultiLineString([lines[i] for i in meta['fragments']]) for _, meta in linked)
    record = {'spans': n, 'fragment_max': max(map(longest, before), default=0),
              'linked_max': max(map(longest, full), default=0),
              'any_fragment': int(before.any(0).sum()), 'any_path': int(full.any(0).sum()),
              'any_path_without_bridges': int(bare.any(0).sum())}
    for key in ('length', 'moss'):
        selected = np.array([r[key+'_review'] for r in rows], dtype=bool)
        record[key+'_review_spans'] = int(full[selected].any(0).sum())
        record[key+'_review_spans_without_bridges'] = int(bare[selected].any(0).sum())
    return record


def summary(rows):
    y = [r['reference'].startswith('power') for r in rows]
    metrics = {'count': len(rows), 'classes': dict(Counter(r['reference'] for r in rows))}
    for key in ('length', 'moss'):
        selected = [r for r in rows if r[key + '_review']]
        metrics[key] = {'selected': len(selected), 'review_classes': dict(Counter(r['reference'] for r in selected)),
                        'review_km': sum(r['length'] for r in selected) / 1000,
                        'bridge_km': sum(sum(r['gaps_m']) for r in selected) / 1000,
                        'ap': float(average_precision_score(y, [r[key] for r in rows])),
                        'auc': float(roc_auc_score(y, [r[key] for r in rows]))}
    return metrics


def main():
    areas = load(las.OUT / 'aois.json')['aois']
    span = load(lc.OUT / 'results.json')['span_m']
    known, _, _ = split_routes(areas)
    data, coverage = [], []
    for a in areas:
        if a['split'] == 'test_se':
            continue
        aid = a['aoi_id']
        it = las.load_item(a)
        features = load(las.OUT / 'objects' / f'{aid}_objects_epsg3301.geojson')['features']
        lines = [shape(f['geometry']) for f in features if f['properties']['map'] == 'V5_LAS']
        linked = list(lc.paths(lines, 3 * span))
        rows = []
        for ln, meta in linked:
            xy, _ = las.profile_points(ln)
            prob = sample_raster(it['maps']['MOSS_max'], xy, it['transform'])
            if not np.isfinite(prob).any():
                raise ValueError(f'No MOSS coverage for {aid}')
            median = float(np.nanmedian(prob))
            rows.append(meta | {'aoi': aid, 'split': a['split'], 'length': ln.length, 'road_median': median,
                                'moss': ln.length * (1 - median),
                                'reference': las.seg_truth({'geom': ln}, it)})
        review(rows)
        data.extend(rows)
        for way, coords in known[aid]:
            coverage.append({'aoi': aid, 'split': a['split'], 'way': way,
                             'length_m': LineString(coords).length,
                             **span_coverage(coords, lines, linked, rows)})
        # Keep candidate geometry and annotations local for error inspection.
        save(OUT / 'review' / f'{aid}_epsg3301.geojson', {'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'geometry': mapping(line), 'properties': row}
            for (line, _), row in zip(linked, rows)]})
        del it
    result = {split: summary([r for r in data if r['split'] == split]) for split in ('dev', 'test_v5')}
    save(OUT / 'review.json', {'metrics': result, 'coverage': coverage})
    print(result)
    for row in coverage:
        if row['split'] == 'test_v5':
            print(row)


if __name__ == '__main__':
    main()
