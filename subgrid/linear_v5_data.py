"""v5 data: land-cover edges (dev + test) and a fresh 10 x 10 km test cohort.

Commands
  edges        ETAK land-cover polygons and tree lines -> per-AOI edge rasters (runs/linear-v5/edges/)
  select-test  choose large test AOIs far from every v3 AOI (runs/linear-v5/cohort-test.json)
  acquire-test Sentinel-2 2020-2025, WorldCover, OSM (v3 layers) + ETAK/OSM linear references + land cover
  labels-test  LAS labels for the test AOIs (same rules as v4)

  python -m subgrid.linear_v5_data edges
  python -m subgrid.linear_v5_data select-test
  python -m subgrid.linear_v5_data acquire-test
  python -m subgrid.linear_v5_data labels-test

"Edges" are mapped boundaries between woody vegetation or arable land and other land cover, plus
ETAK tree lines, away from any mapped linear reference. They are one-sided structures (or hedgerows)
that a strip detector should not report as linear anthropogenic structures.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, mapping, shape

from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.linear_v4_data import (ALL_CLASSES, CLASSES, ETAK_ATTR, ETAK_LAYERS, FETCH_BUFFER_M, IGNORE_CLASSES,
                                    IGNORE_CLASS_HALF_WIDTH, IGNORE_TO, POS_HALF_WIDTH, ROOT, _lines, build_labels,
                                    cohort_dev, fetch_etak, grid_of, osm_query, overpass_allow_empty, pixel_xy)

OUT = ROOT / 'runs' / 'linear-v5'
RAW_LC = ROOT / 'data' / 'raw' / 'etak-landcover-20261211'
TEST_AOIS = OUT / 'test_aois'
TEST_ETAK = ROOT / 'data' / 'raw' / 'etak-linear-test-20261211'
TEST_OSM = ROOT / 'data' / 'raw' / 'osm-linear-test-20261211'
DEV_COHORT = ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'
ALL_V3_COHORT = ROOT / 'runs' / 'corridor-v3' / 'cohort.json'
TEST_COHORT = OUT / 'cohort-test.json'
LC_POLY = ['e_305_puittaimestik_a', 'e_303_haritav_maa_a']        # boundaries of these polygons are edges
LC_LINE = ['e_305_puittaimestik_j']                                # tree lines / hedgerows
EDGE_NEAR_M = 10.0          # pixel counts as an edge pixel within this distance of an edge line
EDGE_CLEAR_OF_REF_M = 25.0  # edges closer than this to any mapped linear reference are not edges
TEST_SIZE_M = 10000.0


def fetch_etak_paged(layer, bounds, page=5000):
    """Like v4 fetch_etak but pages through large results."""
    import requests

    from subgrid.corridor_data import UA
    from subgrid.linear_v4_data import WFS
    x0, y0, x1, y1 = bounds
    feats, urls, start = [], [], 0
    while True:
        params = {'service': 'WFS', 'version': '2.0.0', 'request': 'GetFeature', 'typeNames': f'etak:{layer}',
                  'bbox': f'{y0},{x0},{y1},{x1},urn:ogc:def:crs:EPSG::3301', 'outputFormat': 'application/json',
                  'srsName': 'EPSG:3301', 'count': page, 'startIndex': start, 'sortBy': 'fid'}
        for i in range(5):
            try:
                r = requests.get(WFS, params=params, timeout=300, headers=UA)
                r.raise_for_status()
                d = r.json()
                break
            except Exception as e:  # noqa: BLE001
                if i == 4:
                    raise RuntimeError(f'ETAK {layer} failed: {e}')
                time.sleep(5 * 2 ** i)
        feats += d['features']
        urls.append(r.url)
        if len(d['features']) < page:
            break
        start += page
    return urls, {'type': 'FeatureCollection', 'features': feats}


def fetch_landcover(aid, bounds):
    fb = (bounds[0] - FETCH_BUFFER_M, bounds[1] - FETCH_BUFFER_M, bounds[2] + FETCH_BUFFER_M, bounds[3] + FETCH_BUFFER_M)
    d = RAW_LC / aid
    d.mkdir(parents=True, exist_ok=True)
    man_path = d / 'manifest.json'
    man = load(man_path) if man_path.exists() else {'aoi_id': aid, 'fetch_bounds_epsg3301': fb, 'layers': {}}
    for layer in LC_POLY + LC_LINE:
        p = d / f'{layer}.geojson'
        if p.exists() and layer in man['layers']:
            continue
        urls, fc = fetch_etak_paged(layer, fb)
        save(p, fc)
        man['layers'][layer] = {'urls': urls, 'retrieved_utc': now(), 'features': len(fc['features']), 'sha256': sha(p)}
        save(man_path, man | {'attribution': ETAK_ATTR})
        time.sleep(1.0)
    return man


def edge_raster(aid, bounds, aois_dir, label_npz):
    """Edge class raster: 1 = land-cover boundary, 2 = tree line; 0 elsewhere (and wherever a reference is near)."""
    transform, shp = grid_of(aid, aois_dir)
    pts = pixel_xy(transform, shp)
    h, w = shp
    aoi = box(*bounds).buffer(50)
    d = RAW_LC / aid
    bnd = []
    for layer in LC_POLY:
        for f in load(d / f'{layer}.geojson')['features']:
            if f.get('geometry') is None:
                continue
            g = shape(f['geometry']).boundary.intersection(aoi)
            bnd += _lines(g)
    tl = []
    for f in load(d / f'{LC_LINE[0]}.geojson')['features']:
        if f.get('geometry') is not None:
            tl += _lines(shape(f['geometry']).intersection(aoi))
    d_edge = (shapely.distance(pts, shapely.union_all(bnd)).reshape(h, w).astype('float32') if bnd
              else np.full((h, w), np.inf, 'float32'))
    d_tree = (shapely.distance(pts, shapely.union_all(tl)).reshape(h, w).astype('float32') if tl
              else np.full((h, w), np.inf, 'float32'))
    lab = np.load(label_npz)
    d_ref = np.min(np.stack([lab[f'd{c}'].astype('float32') for c in ALL_CLASSES]), axis=0)
    clear = d_ref > EDGE_CLEAR_OF_REF_M
    edge = np.zeros((h, w), np.uint8)
    edge[(d_edge <= EDGE_NEAR_M) & clear] = 1
    edge[(d_tree <= EDGE_NEAR_M) & clear] = 2
    return edge, d_edge, d_tree, {'boundary_km': round(sum(g.length for g in bnd) / 1000, 1),
                                  'treeline_km': round(sum(g.length for g in tl) / 1000, 1)}


def edges(args):
    out = OUT / 'edges'
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    _, dev = cohort_dev(DEV_COHORT)
    jobs += [(e['aoi_id'], tuple(e['bounds']), ROOT / 'runs' / 'corridor-v3' / 'aois', ROOT / 'runs' / 'linear-v4' / 'labels')
             for e in dev]
    if TEST_COHORT.exists() and args.include_test:
        jobs += [(e['aoi_id'], tuple(e['bounds']), TEST_AOIS, OUT / 'test_labels') for e in load(TEST_COHORT)['aois']]
    summary = {}
    for aid, bounds, aois_dir, label_dir in jobs:
        fetch_landcover(aid, bounds)
        edge, d_edge, d_tree, info = edge_raster(aid, bounds, aois_dir, label_dir / f'{aid}.npz')
        np.savez_compressed(out / f'{aid}.npz', edge=edge, d_edge=np.minimum(d_edge, 999).astype('float16'),
                            d_tree=np.minimum(d_tree, 999).astype('float16'))
        summary[aid] = info | {'edge_px': int((edge == 1).sum()), 'treeline_px': int((edge == 2).sum()),
                               'px': int(edge.size)}
        print(aid, summary[aid], flush=True)
    save(out / 'edges_summary.json', {'created_utc': now(), 'python_source_commit': commit(),
                                      'polygon_layers': LC_POLY, 'line_layers': LC_LINE,
                                      'edge_near_m': EDGE_NEAR_M, 'clear_of_reference_m': EDGE_CLEAR_OF_REF_M,
                                      'aois': summary})


# ---------- fresh test cohort ----------

def select_test(args):
    from subgrid.corridor_v3_data import describe_window, lines_ge_kv, worldcover_stats
    lines = lines_ge_kv(ROOT / 'data' / 'raw' / 'osm-power-lines-estonia-20261208' / 'overpass_lines.json', min_kv=35.0)
    tree = shapely.STRtree([l['geom'] for l in lines])
    v3 = load(ALL_V3_COHORT)['aois'] + [e for e in load(DEV_COHORT)['aois'] if e['split'] != 'dev']
    existing = [box(*e['bounds']) for e in v3]
    used_names = set()
    for e in load(DEV_COHORT)['aois']:
        used_names.update(e.get('names', []))
    S = TEST_SIZE_M
    cands = []
    for l in lines:
        if l['kv'] < 110:
            continue
        for dd in np.arange(1000.0, l['geom'].length, args.step):
            p = l['geom'].interpolate(dd)
            b = [round(p.x - S / 2, 2), round(p.y - S / 2, 2), round(p.x + S / 2, 2), round(p.y + S / 2, 2)]
            g = box(*b)
            if min(g.distance(eb) for eb in existing) < args.min_distance:
                continue
            info = describe_window(b, lines, tree)
            if info['hv_length_m'] < args.min_line_m:
                continue
            cands.append({'bounds': b, 'cx': round(p.x, 1), 'cy': round(p.y, 1), **info})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(cands)
    chosen, boxes = [], []
    want = {330.0: args.n // 2, 110.0: args.n - args.n // 2}
    for c in cands:
        kvk = 330.0 if (c['max_kv'] or 0) >= 220 else 110.0
        if want[kvk] <= 0:
            continue
        g = box(*c['bounds'])
        if any(g.distance(b) < args.min_spacing for b in boxes):
            continue
        try:
            wc = worldcover_stats(c['bounds'])
        except Exception:  # noqa: BLE001
            continue
        if not (0.25 <= wc['tree_fraction'] <= 0.85 and wc['water_fraction'] < 0.10 and wc['valid_fraction'] > 0.98):
            continue
        c.update(wc)
        chosen.append(c)
        boxes.append(g)
        want[kvk] -= 1
        if len(chosen) == args.n:
            break
    for i, c in enumerate(chosen, 1):
        c.update({'aoi_id': f'test_v5_{i:02d}', 'split': 'test_v5'})
    doc = {
        'created_utc': now(), 'python_source_commit': commit(),
        'criteria': {'size_m': S, 'centred_on': 'OSM power line >= 110 kV (2026-12-08 snapshot)',
                     'min_distance_to_any_v3_aoi_m': args.min_distance, 'min_spacing_m': args.min_spacing,
                     'min_line_m': args.min_line_m, 'tree_fraction_range': [0.25, 0.85], 'max_water_fraction': 0.10,
                     'seed': args.seed, 'kv_strata': {'>=220 kV': args.n // 2, '110 kV': args.n - args.n // 2}},
        'audit': {'n_candidates': len(cands),
                  'min_distance_to_v3_km': [round(min(box(*c['bounds']).distance(eb) for eb in existing) / 1000, 2)
                                            for c in chosen],
                  'named_lines_shared_with_dev': sorted(used_names & {n for c in chosen for n in c['names']})},
        'aois': chosen,
    }
    save(TEST_COHORT, doc)
    for c in chosen:
        print(c['aoi_id'], c['bounds'], c['max_kv'], c['hv_length_m'], c['names'], c['tree_fraction'])
    print(doc['audit'])


def acquire_test(args):
    from subgrid.corridor_v3_data import acquire_aoi
    doc = load(TEST_COHORT)
    for e in doc['aois']:
        aid = e['aoi_id']
        t0 = time.time()
        acquire_aoi(e, TEST_AOIS)
        bounds = tuple(e['bounds'])
        fb = (bounds[0] - FETCH_BUFFER_M, bounds[1] - FETCH_BUFFER_M, bounds[2] + FETCH_BUFFER_M, bounds[3] + FETCH_BUFFER_M)
        ed = TEST_ETAK / aid
        ed.mkdir(parents=True, exist_ok=True)
        man_path = ed / 'manifest.json'
        man = load(man_path) if man_path.exists() else {'aoi_id': aid, 'fetch_bounds_epsg3301': fb, 'layers': {}}
        for layer in ETAK_LAYERS:
            p = ed / f'{layer}.geojson'
            if p.exists() and layer in man['layers']:
                continue
            urls, fc = fetch_etak_paged(layer, fb)
            save(p, fc)
            man['layers'][layer] = {'urls': urls, 'retrieved_utc': now(), 'features': len(fc['features']), 'sha256': sha(p)}
            save(man_path, man | {'attribution': ETAK_ATTR})
            time.sleep(1.0)
        od = TEST_OSM / aid
        od.mkdir(parents=True, exist_ok=True)
        op = od / 'overpass_linear.json'
        if not op.exists():
            q = osm_query(fb)
            (od / 'linear.ql').write_text(q)
            url, content, data, failures = overpass_allow_empty(q)
            op.write_bytes(content)
            save(od / 'manifest.json', {'aoi_id': aid, 'provider': url, 'retrieved_utc': now(),
                                        'timestamp_osm_base': data['osm3s'].get('timestamp_osm_base'),
                                        'ways': len(data['elements']), 'failures': failures, 'sha256': sha(op),
                                        'attribution': '© OpenStreetMap contributors; ODbL 1.0'})
        fetch_landcover(aid, bounds)
        print(aid, f'acquired in {time.time() - t0:.0f}s', flush=True)


def labels_test(args):
    doc = load(TEST_COHORT)
    out = OUT / 'test_labels'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for e in doc['aois']:
        aid = e['aoi_id']
        y, cls, dist, refs = build_labels(aid, TEST_AOIS, TEST_ETAK, TEST_OSM)
        np.savez_compressed(out / f'{aid}.npz', y=y, cls=cls,
                            **{f'd{c}': np.minimum(dist[c], 999).astype('float16') for c in ALL_CLASSES})
        aoi = box(*e['bounds'])
        feats = [{'type': 'Feature', 'geometry': mapping(g),
                  'properties': {'cls': r['cls'], 'cls_name': ALL_CLASSES[r['cls']], 'source': r['source']}}
                 for r in refs for g in [r['geom'].intersection(aoi.buffer(FETCH_BUFFER_M))] if not g.is_empty]
        save(out / f'{aid}_reference_epsg3301.geojson', {'type': 'FeatureCollection', 'features': feats})
        summary[aid] = {'positive_px': int((y == 1).sum()), 'ignore_px': int((y == -1).sum()),
                        'negative_px': int((y == 0).sum()),
                        'positive_by_class_px': {CLASSES[c]: int((cls == c).sum()) for c in CLASSES}}
        print(aid, summary[aid], flush=True)
    save(out / 'labels_summary.json', {'created_utc': now(), 'python_source_commit': commit(), 'classes': CLASSES,
                                       'ignore_classes': IGNORE_CLASSES, 'pos_half_width_m': POS_HALF_WIDTH,
                                       'ignore_to_m': IGNORE_TO, 'ignore_class_half_width_m': IGNORE_CLASS_HALF_WIDTH,
                                       'aois': summary})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('edges')
    p.add_argument('--include-test', action='store_true')
    p = sub.add_parser('select-test')
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--min-distance', type=float, default=10000.0)
    p.add_argument('--min-spacing', type=float, default=10000.0)
    p.add_argument('--min-line-m', type=float, default=6000.0)
    p.add_argument('--step', type=float, default=2000.0)
    p.add_argument('--seed', type=int, default=20261211)
    sub.add_parser('acquire-test')
    sub.add_parser('labels-test')
    a = ap.parse_args()
    {'edges': edges, 'select-test': select_test, 'acquire-test': acquire_test, 'labels-test': labels_test}[a.cmd](a)


if __name__ == '__main__':
    main()
