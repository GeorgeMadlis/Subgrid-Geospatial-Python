"""Acquire harmonised layers for corridor detection and select a comparable test AOI.

Subcommands:
  estonia-lines  OSM power=line ways in Estonia (for test AOI screening)
  select-aoi     rank same-size candidate windows along high-voltage lines
  acquire        Sentinel-2 L2A bands, ESA WorldCover and OSM layers on one AOI grid

All rasters share one grid: EPSG:3301, 10 m, origin at the AOI's (xmin, ymax).
Data: (c) OpenStreetMap contributors (ODbL 1.0); Copernicus Sentinel data 2025;
ESA WorldCover 2021 v200 (CC BY 4.0).
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from shapely.geometry import LineString, box, mapping, shape
from shapely.ops import transform as shp_transform

ROOT = Path(__file__).resolve().parent.parent
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
OVERPASS = ['https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter',
            'https://maps.mail.ru/osm/tools/overpass/api/interpreter']
UA = {'User-Agent': 'Subgrid-Geospatial-Python/1.0 (research)'}
S2_BANDS = {'B02': 10, 'B03': 10, 'B04': 10, 'B08': 10, 'B05': 20, 'B06': 20, 'B07': 20, 'B8A': 20, 'B11': 20, 'B12': 20}
CLEAR_SCL = [4, 5, 6, 7]
TO_M = Transformer.from_crs('OGC:CRS84', 'EPSG:3301', always_xy=True).transform
TO_LL = Transformer.from_crs('EPSG:3301', 'OGC:CRS84', always_xy=True).transform
OSM_ATTR = '© OpenStreetMap contributors; Open Database License: https://www.openstreetmap.org/copyright'


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
def commit(): return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def get(url, **kw):
    err = None
    for i in range(4):
        try:
            r = requests.get(url, timeout=60, headers=UA, **kw); r.raise_for_status(); return r
        except requests.RequestException as e:
            err = e; time.sleep(5 * 2 ** i)
    raise RuntimeError(str(err))


def overpass(query):
    failures = []
    for attempt in range(2):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={'data': query}, timeout=320, headers=UA); r.raise_for_status()
                data = r.json()
                if 'elements' not in data or 'osm3s' not in data or data.get('remark'):
                    raise ValueError('Incomplete Overpass response: ' + str(data.get('remark'))[:200])
                if not data['elements']: raise ValueError('Empty Overpass response')
                return url, r.content, failures
            except (requests.RequestException, ValueError) as e:
                failures.append({'endpoint': url, 'attempt': attempt + 1, 'utc': now(), 'error': str(e)[:300]})
        time.sleep(20)
    raise SystemExit('All Overpass endpoints failed:\n' + json.dumps(failures, indent=2))


def grid_for(bounds, res=10):
    xmin, ymin, xmax, ymax = bounds
    return from_origin(xmin, ymax, res, res), math.ceil((ymax - ymin) / res), math.ceil((xmax - xmin) / res)


def voltage_kv(tags):
    """Maximum voltage in kV from an OSM voltage tag, or None."""
    vals = []
    for part in str(tags.get('voltage', '')).replace(',', ';').split(';'):
        try: vals.append(float(part) / 1000)
        except ValueError: pass
    return max(vals) if vals else None


# ---------- Estonia-wide line screen ----------

def estonia_lines(args):
    out = Path(args.out)
    if out.exists(): raise SystemExit(f'Output exists: {out}')
    q = ('[out:json][timeout:300];area["ISO3166-1"="EE"][admin_level=2]->.ee;'
         'way["power"="line"](area.ee);out tags geom;')
    url, raw, failures = overpass(q)
    out.mkdir(parents=True)
    (out / 'lines.ql').write_text(q + '\n'); (out / 'overpass_lines.json').write_bytes(raw)
    data = json.loads(raw)
    save(out / 'manifest.json', {'layer': 'OSM power=line ways in Estonia', 'provider': url, 'retrieved_utc': now(),
                                 'timestamp_osm_base': data['osm3s'].get('timestamp_osm_base'), 'ways': len(data['elements']),
                                 'failures': failures, 'attribution': OSM_ATTR, 'licence': 'ODbL 1.0',
                                 'files': {p: {'sha256': sha(out / p)} for p in ['lines.ql', 'overpass_lines.json']}})
    print(out, len(data['elements']), 'ways')


def lines_from(raw_path, min_kv):
    out = []
    for e in load(raw_path)['elements']:
        kv = voltage_kv(e.get('tags', {}))
        if e['type'] != 'way' or len(e.get('geometry', [])) < 2 or kv is None or kv < min_kv: continue
        g = shp_transform(TO_M, LineString([(p['lon'], p['lat']) for p in e['geometry']]))
        out.append({'id': e['id'], 'kv': kv, 'name': e['tags'].get('name'), 'geom': g})
    return out


def worldcover_tree_fraction(bounds):
    arr, _ = worldcover_window(bounds)
    valid = arr > 0
    return float((arr[valid] == 10).mean()) if valid.any() else float('nan')


def select_aoi(args):
    out = Path(args.out)
    train_bounds = load(args.train_config)['aoi']['bounds']
    tb = box(*train_bounds); W, H = tb.bounds[2] - tb.bounds[0], tb.bounds[3] - tb.bounds[1]
    lines = lines_from(Path(args.lines) / 'overpass_lines.json', args.min_kv)
    tree = shapely.STRtree([l['geom'] for l in lines])
    def describe(b):
        g = box(*b); idx = tree.query(g, predicate='intersects')
        parts = [(lines[i], lines[i]['geom'].intersection(g).length) for i in idx]
        return {'hv_length_m': round(sum(p for _, p in parts), 1), 'ways': sorted({l['id'] for l, p in parts if p > 0}),
                'names': sorted({l['name'] or '' for l, p in parts if p > 0}), 'max_kv': max([l['kv'] for l, _ in parts], default=None)}
    train = describe(train_bounds)
    train['tree_fraction_worldcover'] = worldcover_tree_fraction(train_bounds)
    train_names = set(n for n in train['names'] if n)
    cands = []
    for l in lines:
        for d in np.arange(0, l['geom'].length, args.step):
            p = l['geom'].interpolate(d)
            b = [round(p.x - W / 2, 2), round(p.y - H / 2, 2), round(p.x + W / 2, 2), round(p.y + H / 2, 2)]
            if box(*b).distance(tb) < args.min_distance: continue
            c = describe(b)
            ratio = c['hv_length_m'] / train['hv_length_m']
            if not (1 / args.length_tolerance <= ratio <= args.length_tolerance): continue
            c.update({'bounds': b, 'seed_way': l['id'], 'length_ratio': round(ratio, 3),
                      'shares_named_line_with_train': bool(train_names & set(c['names'])),
                      'distance_to_train_km': round(box(*b).distance(tb) / 1000, 1)})
            cands.append(c)
    # Stage 1: geometry only; prefer different named lines, then length similarity; dedupe overlapping windows.
    cands.sort(key=lambda c: (c['shares_named_line_with_train'], abs(math.log(c['length_ratio']))))
    shortlist = []
    for c in cands:
        if all(box(*c['bounds']).intersection(box(*s['bounds'])).area == 0 for s in shortlist): shortlist.append(c)
        if len(shortlist) >= args.shortlist: break
    # Stage 2: forest context from WorldCover for the shortlist only.
    for c in shortlist:
        try: c['tree_fraction_worldcover'] = worldcover_tree_fraction(c['bounds'])
        except Exception as e: c['tree_fraction_worldcover'] = None; c['error'] = str(e)[:200]
        tf = c['tree_fraction_worldcover']
        c['score'] = None if tf is None else round(abs(tf - train['tree_fraction_worldcover']) + 0.5 * abs(math.log(c['length_ratio']))
                                                     + (1.0 if c['shares_named_line_with_train'] else 0.0), 4)
    ranked = sorted([c for c in shortlist if c['score'] is not None], key=lambda c: c['score'])
    if not ranked: raise SystemExit('No candidate could be scored')
    save(out / 'aoi_selection.json', {
        'created_utc': now(), 'python_source_commit': commit(), 'command': 'python -m subgrid.corridor_data ' + ' '.join(sys.argv[1:]),
        'lines_source': str(Path(args.lines) / 'overpass_lines.json'), 'lines_sha256': sha(Path(args.lines) / 'overpass_lines.json'),
        'criteria': {'window_size_m': [round(W, 2), round(H, 2)], 'min_voltage_kv': args.min_kv, 'seed_step_m': args.step,
                     'min_distance_to_train_m': args.min_distance, 'length_ratio_range': [round(1 / args.length_tolerance, 3), args.length_tolerance],
                     'score': '|tree fraction - train| + 0.5 |log(length ratio)| + 1 if a named line is shared with the training AOI (lower is better)',
                     'note': 'Uses only OSM line geometry and WorldCover 2021; no Sentinel imagery or model output is used for selection.'},
        'train': {'bounds': train_bounds, **train}, 'candidates_after_geometry_filter': len(cands), 'shortlist_ranked': ranked,
        'selected': ranked[0]})
    print(json.dumps({'train': train, 'selected': ranked[0], 'n_candidates': len(cands)}, indent=1))


# ---------- per-AOI acquisition ----------

class Signer:
    """Anonymous collection SAS token, reused until shortly before expiry."""
    def __init__(self): self.tokens = {}
    def __call__(self, href):
        coll = 'esa-worldcover' if 'esa-worldcover' in href or 'esa' in href.split('/')[2] else 'sentinel-2-l2a'
        tok, t = self.tokens.get(coll, (None, 0))
        if tok is None or time.time() - t > 1800:
            tok = get(f'https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}').json()['token']; self.tokens[coll] = (tok, time.time())
        return href + '?' + tok
SIGNER = Signer()


def read_window(href, grid, h, w, resampling, dtype=None):
    with rasterio.open(SIGNER(href)) as src:
        dest = np.zeros((h, w), dtype=dtype or src.dtypes[0])
        reproject(source=rasterio.band(src, 1), destination=dest, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=src.nodata, dst_transform=grid, dst_crs='EPSG:3301', dst_nodata=0, resampling=resampling, num_threads=2)
        return dest, {'href': href, 'native_crs': str(src.crs), 'native_resolution': list(src.res), 'resampling': resampling.name}


def worldcover_window(bounds):
    grid, h, w = grid_for(bounds)
    ll = shp_transform(TO_LL, box(*bounds)).bounds
    items = get(f'{STAC}/collections/esa-worldcover/items', params={'bbox': ','.join(map(str, ll)), 'limit': 10}).json()['features']
    items = [i for i in items if str(i['properties'].get('esa_worldcover:product_version', '')).startswith('2') or '2021' in i['id']]
    if not items: raise ValueError('No WorldCover 2021 item')
    out = np.zeros((h, w), np.uint8); metas = []
    for it in items:
        arr, meta = read_window(it['assets']['map']['href'], grid, h, w, Resampling.nearest, 'uint8')
        out = np.where(out == 0, arr, out); metas.append({'item_id': it['id'], **meta})
    return out, metas


def write_tif(path, arr, grid, nodata=0, desc=None):
    with rasterio.open(path, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype,
                       crs='EPSG:3301', transform=grid, nodata=nodata, compress='deflate') as dst:
        dst.write(arr, 1)
        if desc: dst.set_band_description(1, desc)


def fc(features): return {'type': 'FeatureCollection', 'attribution': OSM_ATTR, 'features': features}


def acquire(args):
    run = Path(args.run); run.mkdir(parents=True, exist_ok=True)
    bounds = [float(x) for x in args.bounds]; aoi = box(*bounds); grid, h, w = grid_for(bounds)
    m = load(run / 'manifest.json') if (run / 'manifest.json').exists() else {'layers': {}, 'failures': {}}
    m.update({'purpose': args.purpose, 'name': args.name, 'acquire_command': 'python -m subgrid.corridor_data ' + ' '.join(sys.argv[1:]),
              'python_source_commit': commit(), 'updated_utc': now(), 'crs': 'EPSG:3301', 'aoi_bounds': bounds,
              'grid': {'crs': 'EPSG:3301', 'transform': list(grid)[:6], 'width': w, 'height': h, 'pixel_size_m': 10}})
    if not (run / 'aoi.geojson').exists():
        save(run / 'aoi.geojson', fc([{'type': 'Feature', 'geometry': mapping(shp_transform(TO_LL, aoi)), 'properties': {'version': args.name + ' rectangle EPSG:3301', 'bounds_epsg3301': bounds}}]))
    ll = shp_transform(TO_LL, aoi).bounds

    # Sentinel-2 L2A: all 10 surface-reflectance bands and SCL on the 10 m grid.
    if not (run / 's2.tif').exists():
        if args.item:
            item = get(f'{STAC}/collections/sentinel-2-l2a/items/{args.item}').json(); scores = [{'id': args.item, 'pinned': True}]
        else:
            feats = get(f'{STAC}/collections/sentinel-2-l2a/items', params={'bbox': ','.join(map(str, ll)), 'datetime': args.date_range, 'limit': 100}).json()['features']
            feats = sorted(feats, key=lambda f: f['properties'].get('eo:cloud_cover', 100))[:args.candidates]; scores = []
            for f in feats:
                try:
                    scl, _ = read_window(f['assets']['SCL']['href'], grid, h, w, Resampling.nearest)
                    scores.append({'id': f['id'], 'datetime': f['properties']['datetime'], 'scene_cloud_percent': f['properties'].get('eo:cloud_cover'),
                                   'aoi_clear_fraction': float(np.isin(scl, CLEAR_SCL).mean())})
                except Exception as e: scores.append({'id': f['id'], 'error': str(e)[:200]})
            ok = [s for s in scores if 'aoi_clear_fraction' in s]
            target = datetime.fromisoformat(args.target_date) if args.target_date else None
            best = max(ok, key=lambda s: (round(s['aoi_clear_fraction'], 3), -abs((datetime.fromisoformat(s['datetime'][:10]) - target).days) if target else 0))
            item = next(f for f in feats if f['id'] == best['id'])
        bands, metas = [], {}
        for b, res in S2_BANDS.items():
            arr, meta = read_window(item['assets'][b]['href'], grid, h, w, Resampling.bilinear, 'uint16'); bands.append(arr); metas[b] = meta
        scl, metas['SCL'] = read_window(item['assets']['SCL']['href'], grid, h, w, Resampling.nearest, 'uint8')
        with rasterio.open(run / 's2.tif', 'w', driver='GTiff', height=h, width=w, count=len(bands), dtype='uint16', crs='EPSG:3301',
                           transform=grid, nodata=0, compress='deflate') as dst:
            for k, (b, arr) in enumerate(zip(S2_BANDS, bands), 1): dst.write(arr, k); dst.set_band_description(k, b)
        write_tif(run / 'SCL.tif', scl, grid, desc='SCL')
        write_tif(run / 'B08.tif', bands[list(S2_BANDS).index('B08')], grid, desc='B08')  # grid source for subgrid.sentinel1
        baseline = item['properties'].get('s2:processing_baseline')
        m['layers']['sentinel2'] = {'status': 'success', 'item_id': item['id'], 'acquisition_datetime': item['properties']['datetime'],
                                    'processing_baseline': baseline, 'mgrs_tile': item['properties'].get('s2:mgrs_tile'),
                                    'boa_offset': -1000 if baseline and float(baseline) >= 4 else 0,
                                    'reflectance': '(DN + boa_offset) / 10000', 'bands': list(S2_BANDS), 'native_resolution_m': S2_BANDS,
                                    'assets': metas, 'candidate_scores': scores, 'catalogue': STAC, 'retrieved_utc': now(),
                                    'harmonisation': '20 m bands bilinearly resampled to the 10 m grid (no added information); SCL nearest',
                                    'licence': 'Copernicus Sentinel data terms'}

    if not (run / 'worldcover.tif').exists():
        wc, metas = worldcover_window(bounds); write_tif(run / 'worldcover.tif', wc, grid, desc='ESA WorldCover 2021 class')
        m['layers']['worldcover'] = {'status': 'success', 'product': 'ESA WorldCover 10 m 2021 v200', 'items': metas, 'retrieved_utc': now(),
                                     'resampling': 'nearest (categorical)', 'licence': 'CC BY 4.0, © ESA WorldCover project 2021',
                                     'class_counts': {str(int(k)): int(v) for k, v in zip(*np.unique(wc, return_counts=True))}}

    # OSM: power lines with their nodes (subgrid.sentinel1 format), towers/poles, roads and railways.
    osm_dir = run / 'osm'
    if not (osm_dir / 'overpass_power.json').exists():
        e = aoi.buffer(args.osm_margin).bounds; el = shp_transform(TO_LL, box(*e)).bounds
        bb = f'{ll[1]},{ll[0]},{ll[3]},{ll[2]}'; ebb = f'{el[1]},{el[0]},{el[3]},{el[2]}'
        qp = (f'[out:json][timeout:180];way["power"~"^(line|minor_line|cable)$"]({bb})->.w;'
              f'(.w;node(w.w)({ebb});node["power"~"^(tower|pole)$"]({bb}););out meta;')
        qt = f'[out:json][timeout:180];(way["highway"]({bb});way["railway"]({bb}););out tags geom;'
        osm_dir.mkdir(exist_ok=True); info = {}
        for name, q in [('power', qp), ('transport', qt)]:
            url, raw, failures = overpass(q)
            (osm_dir / f'{name}.ql').write_text(q + '\n'); (osm_dir / f'overpass_{name}.json').write_bytes(raw)
            info[name] = {'provider': url, 'timestamp_osm_base': json.loads(raw)['osm3s'].get('timestamp_osm_base'), 'failures': failures,
                          'sha256': sha(osm_dir / f'overpass_{name}.json')}
        m['layers']['osm'] = {'status': 'success', **info, 'retrieved_utc': now(), 'attribution': OSM_ATTR, 'licence': 'ODbL 1.0',
                              'node_margin_m': args.osm_margin,
                              'limitations': 'Volunteer-mapped; completeness, currency and position are unverified; not ground truth.'}
    m['files'] = {str(p.relative_to(run)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(run.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    save(run / 'manifest.json', m); print(run / 'manifest.json')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('estonia-lines'); a.add_argument('--out', required=True); a.set_defaults(func=estonia_lines)
    a = sub.add_parser('select-aoi'); a.add_argument('--lines', required=True); a.add_argument('--out', required=True)
    a.add_argument('--train-config', default=str(ROOT / 'tasks/parnu-corridor.json')); a.add_argument('--min-kv', type=float, default=110)
    a.add_argument('--step', type=float, default=1000); a.add_argument('--min-distance', type=float, default=30000)
    a.add_argument('--length-tolerance', type=float, default=1.5); a.add_argument('--shortlist', type=int, default=15); a.set_defaults(func=select_aoi)
    a = sub.add_parser('acquire'); a.add_argument('--run', required=True); a.add_argument('--bounds', nargs=4, required=True, metavar=('XMIN', 'YMIN', 'XMAX', 'YMAX'))
    a.add_argument('--name', required=True); a.add_argument('--purpose', required=True, choices=['train', 'test'])
    a.add_argument('--item', help='Pin a Sentinel-2 L2A item id'); a.add_argument('--date-range', default='2025-08-01T00:00:00Z/2025-09-30T23:59:59Z')
    a.add_argument('--target-date', help='Tie-break equal clear fractions by closeness to this date'); a.add_argument('--candidates', type=int, default=8)
    a.add_argument('--osm-margin', type=float, default=1500); a.set_defaults(func=acquire)
    args = p.parse_args(); args.func(args)


if __name__ == '__main__': main()
