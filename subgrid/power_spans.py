"""Audit the saved LAS path ranking against the fixed tower placement cohort."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiLineString, shape

from subgrid import linked_corridors as lc, moss_las_eval as las, tower_profiles
from subgrid.corridor_data import load, save, sha
from subgrid.linear_v4_data import osm_class
from subgrid.tower_worker import OUT as TOWER


def path_hits(lines, points):
    """Return one boolean per path and span, and coverage of the three positions."""
    distance = shapely.distance(np.asarray(lines, dtype=object)[:, None, None], points[None, :, :])
    near = distance <= 40
    return near.all(axis=2), near.any(axis=0)


def coverage(coords, pieces, linked, metadata):
    """Paths may cover a span using multiple contributing pieces, even without bridges."""
    triples = np.stack((coords[:-1], (coords[:-1] + coords[1:])/2, coords[1:]), axis=1)
    points = shapely.points(triples)
    observed = [MultiLineString([pieces[i] for i in row['fragments']]) for row in metadata]
    chosen = np.asarray([row['moss_review'] for row in metadata], dtype=bool)
    unlinked, near = path_hits(pieces, points)
    full, _ = path_hits(linked, points)
    bare, _ = path_hits(observed, points)
    return dict(fragment=unlinked.any(0), all_points=near.all(1), midpoint=near[:, 1],
                both_ends=near[:, 0] & near[:, 2], linked=full.any(0), bare=bare.any(0),
                shortlist=full[chosen].any(0), shortlist_bare=bare[chosen].any(0))


def other_runs(spans, valid):
    """Consecutive valid pairs on a single other/unknown-voltage OSM way."""
    run = []
    for i, span in enumerate(spans):
        if span['vcls'] != 'mv' or not valid[i]:
            if run:
                yield run
                run = []
            continue
        if run:
            prev = spans[run[-1]]
            if prev['way'] != span['way'] or prev['nodes'][1] != span['nodes'][0]:
                yield run
                run = []
        run.append(i)
    if run:
        yield run


def runs(areas):
    """Reconstruct valid shorter runs. Retain the previous overlap exclusion on development."""
    known, _, _ = tower_profiles.split_routes(areas)
    towers = {row['aoi']: row for row in load(las.OUT / 'towers.json')['towers']}
    blocked = set()
    groups = []
    for a in areas:
        aid = a['aoi_id']
        t = towers[aid]
        features = load(Path(a['dir']) / 'osm' / 'overpass_power.json')['elements']
        ways = {o['id']: tower_profiles.identifiers(o) for o in features if o['type'] == 'way'}
        spans = las.osm_supports(a)[1]
        valid = np.isfinite(np.asarray([t.get('vv_span_ends', []), t.get('vv_span_mid', [])], float)).all(0)
        if a['split'] == 'test_v5':
            classes = {o['id']: osm_class(o.get('tags', {})) for o in features if o['type'] == 'way'}
            if any(classes[s['way']] != (1 if s['vcls'] == 'hv' else 2) for s in spans):
                raise ValueError('Different voltage definitions for the v5 span and line samples')
            for group in other_runs(spans, valid):
                groups.append((a, set(), [spans[i] for i in group]))
        for group in lc.hv_runs(spans, valid=valid):
            first = spans[group[0]]
            ids = ways[first['way']] | {('node', node) for i in group for node in spans[i]['nodes']}
            if a['split'] != 'dev' and len(group) >= lc.N_SPANS:
                blocked.update(ids)
            groups.append((a, ids, [spans[i] for i in group]))
    for a, ids, spans in groups:
        if a['split'] == 'test_se' or (a['split'] == 'dev' and not ids.isdisjoint(blocked)):
            continue
        coords = np.array([spans[0]['a']] + [s['b'] for s in spans])
        if spans[0]['vcls'] == 'hv' and len(spans) >= lc.N_SPANS and not any(
                way == spans[0]['way'] and np.array_equal(xy, coords) for way, xy in known[a['aoi_id']]):
            raise ValueError('Different long-route cohort')
        yield a, spans, coords


def inspect(out):
    areas = load(las.OUT / 'aois.json')['aois']
    review = load(TOWER / 'review.json')['coverage']
    totals, rows = {}, []
    previous = None
    checked = 0
    for a, spans, coords in runs(areas):
        aid = a['aoi_id']
        if aid != previous:
            objects = load(las.OUT / 'objects' / f'{aid}_objects_epsg3301.geojson')['features']
            pieces = [shape(f['geometry']) for f in objects if f['properties']['map'] == 'V5_LAS']
            paths = load(TOWER / 'review' / f'{aid}_epsg3301.geojson')['features']
            linked = [shape(f['geometry']) for f in paths]
            metadata = [f['properties'] for f in paths]
            if sorted(j for r in metadata for j in r['fragments']) != list(range(len(pieces))):
                raise ValueError('Broken fragment indices')
            previous = aid
        flags = coverage(coords, pieces, linked, metadata)
        group = 'long' if len(spans) >= lc.N_SPANS else 'short'
        if spans[0]['vcls'] == 'mv':
            group = 'mv_' + group
        way = spans[0]['way']
        if group == 'long':
            old = next(r for r in review if r['aoi'] == aid and r['way'] == way)
            for k, field in [('fragment', 'any_fragment'), ('linked', 'any_path'),
                             ('bare', 'any_path_without_bridges'), ('shortlist', 'moss_review_spans'),
                             ('shortlist_bare', 'moss_review_spans_without_bridges')]:
                if old[field] != flags[k].sum() or old['spans'] != len(spans):
                    raise ValueError(f'Route mismatch {aid} {way} {field}')
            checked += 1
        flags.update(link_gain=flags['linked'] & ~flags['fragment'],
                     link_loss=flags['fragment'] & ~flags['linked'],
                     rank_loss=flags['linked'] & ~flags['shortlist'],
                     missing_points=~flags['all_points'] & ~flags['linked'],
                     disconnected=flags['all_points'] & ~flags['linked'])
        values = {k: int(v.sum()) for k, v in flags.items()}
        for name in [a['split'], aid]:
            totals.setdefault(name+'_'+group, Counter()).update(dict(values, routes=1, spans=len(spans)))
        for j, span in enumerate(spans):
            rows.append(dict(aoi=aid, split=a['split'], group=group, way=way, kv=span['kv'],
                             node_a=span['nodes'][0], node_b=span['nodes'][1], metres=round(span['m'], 2),
                             x=span['mid'][0], y=span['mid'][1], **{k: int(v[j]) for k, v in flags.items()}))
    if checked != 17 or totals['dev_long']['spans'] != 112 or totals['test_v5_long']['spans'] != 213:
        raise ValueError('Long routes differ from the placement cohort')
    with (out / 'spans.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / 'spans.json', {'totals': totals, 'source_sha256': sha(__file__),
                              'review_sha256': sha(TOWER / 'review.json')})
    for k in ('dev_long', 'test_v5_long', 'test_v5_03_long', 'dev_short', 'test_v5_short',
              'test_v5_mv_long', 'test_v5_mv_short'):
        print(k, totals.get(k, {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    directory = parser.parse_args().out
    directory.mkdir(parents=True, exist_ok=False)
    inspect(directory)
