"""v4 label acquisition: linear anthropogenic structures (LAS) from ETAK and OSM.

For each development AOI of the v3 cohort this module downloads
  * ETAK (Estonian Topographic Database, Maa- ja Ruumiamet WFS) line layers:
    power lines, roads, railways, cutlines (sihid), pipelines, watercourses;
  * OSM ways: highway, railway, power line/minor_line/cable, waterway,
    man_made=cutline/pipeline (Overpass, ``out tags geom``);
and rasterises a unified LAS label on the AOI's 10 m EPSG:3301 grid.

Labels are weak: both sources are maps with their own completeness and
positional errors, and neither is an independent survey of what is visible
in the imagery.

Usage:
  python -m subgrid.linear_v4_data acquire --cohort runs/corridor-v3/cohort-dev29.json
  python -m subgrid.linear_v4_data labels  --cohort runs/corridor-v3/cohort-dev29.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from shapely.geometry import LineString, MultiLineString, box, mapping, shape

from subgrid.corridor_data import OVERPASS, TO_LL, TO_M, UA, commit, load, now, save, sha
from subgrid.corridor_data import voltage_kv

ROOT = Path(__file__).resolve().parent.parent
AOIS_DIR = ROOT / 'runs' / 'corridor-v3' / 'aois'
RAW_ETAK = ROOT / 'data' / 'raw' / 'etak-linear-20261210'
RAW_OSM = ROOT / 'data' / 'raw' / 'osm-linear-20261210'
OUT_DIR = ROOT / 'runs' / 'linear-v4'
WFS = 'https://gsavalik.envir.ee/geoserver/etak/wfs'
ETAK_LAYERS = ['e_601_elektriliin_j', 'e_501_tee_j', 'e_502_roobastee_j', 'e_503_siht_j',
               'e_603_torujuhe_j', 'e_203_vooluveekogu_j']
FETCH_BUFFER_M = 300.0
ETAK_ATTR = 'Eesti topograafia andmekogu (ETAK), Maa- ja Ruumiamet, WFS gsavalik.envir.ee'

# ---- unified class taxonomy ----
# Positive classes (trained and scored as LAS):
CLASSES = {
    1: 'power_hv',     # overhead power line >= 110 kV
    2: 'power_mv',     # power line < 110 kV, or unknown voltage
    3: 'road_major',   # national / main roads
    4: 'road_minor',   # other roads, forest and farm tracks
    5: 'rail',
    6: 'cutline',      # forest cutline (siht), OSM man_made=cutline
    7: 'pipeline',
    8: 'ditch_wide',   # artificial watercourse >= 4 m wide, canal
}
# Ignored classes (neither positive nor negative; detections on them are not false):
IGNORE_CLASSES = {
    20: 'trail',          # paths, footways, ETAK 'Rada'
    21: 'ditch_narrow',   # ditch < 4 m or unknown width
    22: 'natural_water',  # river, stream
    23: 'cable_underground',
}
ALL_CLASSES = {**CLASSES, **IGNORE_CLASSES}
POS_HALF_WIDTH = {1: 15.0, 2: 10.0, 3: 12.0, 4: 10.0, 5: 10.0, 6: 10.0, 7: 10.0, 8: 10.0}
IGNORE_TO = {1: 100.0, 2: 30.0, 3: 25.0, 4: 25.0, 5: 25.0, 6: 25.0, 7: 25.0, 8: 25.0}
IGNORE_CLASS_HALF_WIDTH = 15.0
MAJOR_HIGHWAY = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'motorway_link', 'trunk_link',
                 'primary_link', 'secondary_link', 'tertiary_link'}
MINOR_HIGHWAY = {'unclassified', 'residential', 'service', 'track', 'living_street', 'road'}
TRAIL_HIGHWAY = {'path', 'footway', 'cycleway', 'bridleway', 'steps', 'pedestrian', 'via_ferrata', 'corridor'}


# ---------- download ----------

def cohort_dev(cohort_path):
    doc = load(cohort_path)
    return doc, [e for e in doc['aois'] if e['split'] == 'dev']


def fetch_etak(layer, bounds):
    """WFS 2.0 GetFeature in EPSG:3301. The URN bbox uses northing-first axis order."""
    x0, y0, x1, y1 = bounds
    params = {
        'service': 'WFS', 'version': '2.0.0', 'request': 'GetFeature', 'typeNames': f'etak:{layer}',
        'bbox': f'{y0},{x0},{y1},{x1},urn:ogc:def:crs:EPSG::3301',
        'outputFormat': 'application/json', 'srsName': 'EPSG:3301',
    }
    err = None
    for i in range(5):
        try:
            r = requests.get(WFS, params=params, timeout=180, headers=UA)
            r.raise_for_status()
            d = r.json()
            if 'features' not in d:
                raise ValueError('no features key')
            nm, nr = d.get('numberMatched'), d.get('numberReturned')
            if isinstance(nm, int) and isinstance(nr, int) and nm > nr:
                raise ValueError(f'paged response: matched {nm} > returned {nr}')
            return r.url, r.content, d
        except (requests.RequestException, ValueError) as e:
            err = e
            time.sleep(5 * 2 ** i)
    raise RuntimeError(f'ETAK {layer} failed: {err}')


def overpass_allow_empty(query):
    failures = []
    endpoints = list(OVERPASS) + [u for u in ('https://overpass.kumi.systems/api/interpreter',) if u not in OVERPASS]
    for attempt in range(6):
        for url in endpoints:
            try:
                r = requests.post(url, data={'data': query}, timeout=320, headers=UA)
                r.raise_for_status()
                data = r.json()
                if 'elements' not in data or 'osm3s' not in data or data.get('remark'):
                    raise ValueError('Incomplete Overpass response: ' + str(data.get('remark'))[:200])
                return url, r.content, data, failures
            except (requests.RequestException, ValueError) as e:
                failures.append({'endpoint': url, 'attempt': attempt + 1, 'utc': now(), 'error': str(e)[:300]})
        time.sleep(60 * (attempt + 1))
    raise RuntimeError('All Overpass endpoints failed: ' + json.dumps(failures)[:1500])


def osm_query(bounds):
    x0, y0, x1, y1 = bounds
    lon0, lat0 = TO_LL(x0, y0)
    lon1, lat1 = TO_LL(x1, y1)
    lon2, lat2 = TO_LL(x0, y1)
    lon3, lat3 = TO_LL(x1, y0)
    s, n = min(lat0, lat1, lat2, lat3), max(lat0, lat1, lat2, lat3)
    w, e = min(lon0, lon1, lon2, lon3), max(lon0, lon1, lon2, lon3)
    bb = f'({s},{w},{n},{e})'
    return (
        '[out:json][timeout:240];('
        f'way["highway"]{bb};'
        f'way["railway"]{bb};'
        f'way["power"~"^(line|minor_line|cable)$"]{bb};'
        f'way["waterway"~"^(ditch|drain|canal|river|stream)$"]{bb};'
        f'way["man_made"~"^(cutline|pipeline)$"]{bb};'
        ');out tags geom;'
    )


def acquire(args):
    doc, aois = cohort_dev(args.cohort)
    RAW_ETAK.mkdir(parents=True, exist_ok=True)
    RAW_OSM.mkdir(parents=True, exist_ok=True)
    for e in aois:
        aid = e['aoi_id']
        bounds = tuple(e['bounds'])
        fb = (bounds[0] - FETCH_BUFFER_M, bounds[1] - FETCH_BUFFER_M, bounds[2] + FETCH_BUFFER_M, bounds[3] + FETCH_BUFFER_M)
        ed = RAW_ETAK / aid
        ed.mkdir(exist_ok=True)
        man_path = ed / 'manifest.json'
        man = load(man_path) if man_path.exists() else {'aoi_id': aid, 'fetch_bounds_epsg3301': fb, 'layers': {}}
        for layer in ETAK_LAYERS:
            p = ed / f'{layer}.geojson'
            if p.exists() and layer in man['layers']:
                continue
            url, content, d = fetch_etak(layer, fb)
            p.write_bytes(content)
            man['layers'][layer] = {'url': url, 'retrieved_utc': now(), 'features': len(d['features']), 'sha256': sha(p)}
            save(man_path, man)
            time.sleep(1.0)
        man['attribution'] = ETAK_ATTR
        save(man_path, man)

        od = RAW_OSM / aid
        od.mkdir(exist_ok=True)
        op = od / 'overpass_linear.json'
        if not op.exists():
            q = osm_query(fb)
            (od / 'linear.ql').write_text(q)
            url, content, data, failures = overpass_allow_empty(q)
            op.write_bytes(content)
            save(od / 'manifest.json', {
                'aoi_id': aid, 'provider': url, 'retrieved_utc': now(),
                'timestamp_osm_base': data['osm3s'].get('timestamp_osm_base'),
                'ways': len(data['elements']), 'failures': failures, 'sha256': sha(op),
                'attribution': '© OpenStreetMap contributors; ODbL 1.0',
            })
            time.sleep(3.0)
        print(aid, {k: v['features'] for k, v in man['layers'].items()}, 'osm ways', load(od / 'manifest.json')['ways'], flush=True)


# ---------- classification of source features ----------

def _lines(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    return [g for g in getattr(geom, 'geoms', []) if isinstance(g, LineString)]


def etak_class(layer, props):
    if layer == 'e_601_elektriliin_j':
        kv = props.get('nimipinge')
        return 1 if (kv is not None and kv >= 110) else 2
    if layer == 'e_501_tee_j':
        t = (props.get('tyyp_tekst') or '').lower()
        if 'rada' in t or 'kergliiklus' in t:
            return 20
        if any(k in t for k in ('põhimaantee', 'tugimaantee', 'kõrvalmaantee', 'ramp', 'tänav')):
            return 3 if 'tänav' not in t else 4
        return 4
    if layer == 'e_502_roobastee_j':
        return 5
    if layer == 'e_503_siht_j':
        return 6
    if layer == 'e_603_torujuhe_j':
        return 7
    if layer == 'e_203_vooluveekogu_j':
        t = (props.get('tyyp_tekst') or '').lower()
        if 'kraav' in t or 'kanal' in t:
            w = props.get('laius')
            # ETAK width codes: 10 = 1-2 m, 20 = 2-4 m, 30 = 4-6 m, 40 = 6-8 m, 50 = axis only, higher = wider
            return 8 if (w is not None and w >= 30 and w != 50) or 'kanal' in t else 21
        return 22
    return None


def osm_class(tags):
    if 'power' in tags:
        if tags['power'] == 'cable':
            return 23
        kv = voltage_kv(tags)
        return 1 if (tags['power'] == 'line' and kv is not None and kv >= 110) else 2
    if 'railway' in tags:
        return 5 if tags['railway'] in ('rail', 'narrow_gauge', 'light_rail', 'disused', 'preserved') else None
    if 'highway' in tags:
        h = tags['highway']
        if h in MAJOR_HIGHWAY:
            return 3
        if h in MINOR_HIGHWAY:
            return 4
        if h in TRAIL_HIGHWAY:
            return 20
        return None
    if 'waterway' in tags:
        return 8 if tags['waterway'] == 'canal' else (21 if tags['waterway'] in ('ditch', 'drain') else 22)
    if tags.get('man_made') == 'cutline':
        return 6
    if tags.get('man_made') == 'pipeline':
        loc = tags.get('location', '')
        return 7 if loc != 'underwater' else None
    return None


def reference_lines(aid, etak_dir=None, osm_dir=None):
    """Return list of dicts {cls, source, geom (EPSG:3301 LineString)}."""
    out = []
    ed = (etak_dir or RAW_ETAK) / aid
    for layer in ETAK_LAYERS:
        p = ed / f'{layer}.geojson'
        if not p.exists():
            continue
        for f in load(p)['features']:
            c = etak_class(layer, f['properties'])
            if c is None or f.get('geometry') is None:
                continue
            for g in _lines(shape(f['geometry'])):
                if g.length > 0:
                    out.append({'cls': c, 'source': 'etak', 'layer': layer, 'geom': g})
    op = (osm_dir or RAW_OSM) / aid / 'overpass_linear.json'
    if op.exists():
        for el in load(op)['elements']:
            if el['type'] != 'way' or len(el.get('geometry', [])) < 2:
                continue
            c = osm_class(el.get('tags', {}))
            if c is None:
                continue
            g = LineString([TO_M(q['lon'], q['lat']) for q in el['geometry']])
            if g.length > 0:
                out.append({'cls': c, 'source': 'osm', 'osm_way_id': el['id'], 'geom': g})
    return out


# ---------- rasterised labels ----------

def grid_of(aid, aois_dir=None):
    with rasterio.open((aois_dir or AOIS_DIR) / aid / 'SCL.tif') as src:
        return src.transform, src.shape


def pixel_xy(transform, shape_):
    h, w = shape_
    rows, cols = np.mgrid[0:h, 0:w]
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    return shapely.points(xs.ravel(), ys.ravel())


def build_labels(aid, aois_dir=None, etak_dir=None, osm_dir=None):
    transform, shp = grid_of(aid, aois_dir)
    pts = pixel_xy(transform, shp)
    refs = reference_lines(aid, etak_dir, osm_dir)
    h, w = shp
    dist = {}
    for c in ALL_CLASSES:
        gs = [r['geom'] for r in refs if r['cls'] == c]
        dist[c] = (shapely.distance(pts, shapely.union_all(gs)).reshape(h, w).astype('float32')
                   if gs else np.full((h, w), np.inf, 'float32'))
    y = np.zeros((h, w), np.int8)
    cls = np.zeros((h, w), np.uint8)
    best = np.full((h, w), np.inf, 'float32')
    for c in CLASSES:
        y[(dist[c] <= IGNORE_TO[c]) & (y == 0)] = -1
    for c in IGNORE_CLASSES:
        y[(dist[c] <= IGNORE_CLASS_HALF_WIDTH) & (y == 0)] = -1
    for c in CLASSES:
        pos = dist[c] <= POS_HALF_WIDTH[c]
        y[pos] = 1
        closer = pos & (dist[c] < best)
        cls[closer] = c
        best[closer] = dist[c][closer]
    return y, cls, dist, refs


def labels(args):
    doc, aois = cohort_dev(args.cohort)
    out = OUT_DIR / 'labels'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for e in aois:
        aid = e['aoi_id']
        y, cls, dist, refs = build_labels(aid)
        np.savez_compressed(out / f'{aid}.npz', y=y, cls=cls,
                            **{f'd{c}': np.minimum(dist[c], 999).astype('float16') for c in ALL_CLASSES})
        aoi = box(*e['bounds'])
        feats = []
        for r in refs:
            g = r['geom'].intersection(aoi.buffer(FETCH_BUFFER_M))
            if g.is_empty:
                continue
            feats.append({'type': 'Feature', 'geometry': mapping(g),
                          'properties': {'cls': r['cls'], 'cls_name': ALL_CLASSES[r['cls']], 'source': r['source']}})
        save(out / f'{aid}_reference_epsg3301.geojson', {'type': 'FeatureCollection', 'features': feats})
        length = {}
        for r in refs:
            L = r['geom'].intersection(aoi).length
            k = f"{r['source']}:{ALL_CLASSES[r['cls']]}"
            length[k] = length.get(k, 0.0) + L
        summary[aid] = {
            'positive_px': int((y == 1).sum()), 'ignore_px': int((y == -1).sum()), 'negative_px': int((y == 0).sum()),
            'positive_by_class_px': {CLASSES[c]: int((cls == c).sum()) for c in CLASSES},
            'reference_length_m_inside_aoi': {k: round(v, 1) for k, v in sorted(length.items())},
        }
        print(aid, summary[aid]['positive_px'], summary[aid]['positive_by_class_px'], flush=True)
    save(out / 'labels_summary.json', {
        'created_utc': now(), 'python_source_commit': commit(), 'cohort': str(args.cohort),
        'classes': CLASSES, 'ignore_classes': IGNORE_CLASSES, 'pos_half_width_m': POS_HALF_WIDTH,
        'ignore_to_m': IGNORE_TO, 'ignore_class_half_width_m': IGNORE_CLASS_HALF_WIDTH, 'aois': summary,
    })


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('acquire', 'labels'):
        p = sub.add_parser(name)
        p.add_argument('--cohort', default=str(ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'))
    a = ap.parse_args()
    {'acquire': acquire, 'labels': labels}[a.cmd](a)


if __name__ == '__main__':
    main()
