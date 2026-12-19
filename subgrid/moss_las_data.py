"""Inputs for the MOSS-Lite all-AOI extension: AOI registry, south-east labels, Sentinel-1 RTC stacks.

* ``registry``  writes ``runs/moss-las/aois.json``: every existing AOI with split, grid and label paths.
* ``labels-se`` fetches ETAK and OSM linear references for the ten v3 south-east test AOIs, which had
  power-only labels, and builds v4 LAS labels for them with the unchanged v4 rules.
* ``s1``        reads Sentinel-1 RTC (Planetary Computer ``sentinel-1-rtc``, gamma0 terrain-flattened,
  10 m UTM) for each AOI and writes per-AOI temporal statistics on a 5 m EPSG:3301 grid aligned
  with the AOI's 10 m grid.

All references are mapped data (ETAK, OSM), not field surveys.

Usage:
  python -m subgrid.moss_las_data registry
  python -m subgrid.moss_las_data labels-se
  python -m subgrid.moss_las_data s1 [--date-range 2025-06-01/2025-08-31] [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box, mapping

from subgrid.corridor_data import UA, commit, load, now, save, sha

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'runs' / 'moss-las'
V3_AOIS = ROOT / 'runs' / 'corridor-v3' / 'aois'
V5_TEST_AOIS = ROOT / 'runs' / 'linear-v5' / 'test_aois'
SE_ETAK = ROOT / 'data' / 'raw' / 'etak-linear-se-20261219'
SE_OSM = ROOT / 'data' / 'raw' / 'osm-linear-se-20261219'
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
TOKEN = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/{}'
FETCH_BUFFER_M = 300.0


def registry(args=None):
    """All existing AOIs with grids and label locations (dev_14 stays excluded: missing reference in v3)."""
    aois = []
    dev = load(ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json')['aois']
    full = load(ROOT / 'runs' / 'corridor-v3' / 'cohort.json')['aois']
    for e in dev:
        if e['split'] != 'dev':
            continue
        aois.append({'aoi_id': e['aoi_id'], 'split': 'dev', 'bounds': e['bounds'], 'dir': str(V3_AOIS / e['aoi_id']),
                     'labels': str(ROOT / 'runs' / 'linear-v4' / 'labels'), 'fold': e['dev_fold']})
    for e in full:
        if e['split'] == 'test_se':
            aois.append({'aoi_id': e['aoi_id'], 'split': 'test_se', 'bounds': e['bounds'],
                         'dir': str(V3_AOIS / e['aoi_id']), 'labels': str(OUT / 'labels')})
    for e in load(ROOT / 'runs' / 'linear-v5' / 'cohort-test.json')['aois']:
        aois.append({'aoi_id': e['aoi_id'], 'split': 'test_v5', 'bounds': e['bounds'],
                     'dir': str(V5_TEST_AOIS / e['aoi_id']), 'labels': str(ROOT / 'runs' / 'linear-v5' / 'test_labels')})
    for a in aois:
        with rasterio.open(Path(a['dir']) / 'SCL.tif') as src:
            a['transform'] = list(src.transform)[:6]
            a['shape'] = list(src.shape)
            a['crs'] = str(src.crs)
    save(OUT / 'aois.json', {'created_utc': now(), 'python_source_commit': commit(), 'aois': aois})
    print(len(aois), 'AOIs:', {s: sum(a['split'] == s for a in aois) for s in ('dev', 'test_se', 'test_v5')})
    return aois


def labels_se(args):
    """ETAK + OSM linear references and v4 LAS labels for the ten south-east AOIs (v4 rules unchanged)."""
    from subgrid.linear_v4_data import (ALL_CLASSES, CLASSES, ETAK_ATTR, ETAK_LAYERS, build_labels,
                                        osm_query, overpass_allow_empty)
    from subgrid.linear_v5_data import fetch_etak_paged
    reg = load(OUT / 'aois.json')['aois']
    out = OUT / 'labels'
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for a in [x for x in reg if x['split'] == 'test_se']:
        aid, b = a['aoi_id'], a['bounds']
        fb = (b[0] - FETCH_BUFFER_M, b[1] - FETCH_BUFFER_M, b[2] + FETCH_BUFFER_M, b[3] + FETCH_BUFFER_M)
        ed = SE_ETAK / aid
        ed.mkdir(parents=True, exist_ok=True)
        mp = ed / 'manifest.json'
        man = load(mp) if mp.exists() else {'aoi_id': aid, 'fetch_bounds_epsg3301': fb, 'layers': {}}
        for layer in ETAK_LAYERS:
            p = ed / f'{layer}.geojson'
            if p.exists() and layer in man['layers']:
                continue
            urls, fc = fetch_etak_paged(layer, fb)
            save(p, fc)
            man['layers'][layer] = {'urls': urls, 'retrieved_utc': now(), 'features': len(fc['features']), 'sha256': sha(p)}
            save(mp, man | {'attribution': ETAK_ATTR})
            time.sleep(1.0)
        od = SE_OSM / aid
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
            time.sleep(3.0)
        y, cls, dist, refs = build_labels(aid, V3_AOIS, SE_ETAK, SE_OSM)
        np.savez_compressed(out / f'{aid}.npz', y=y, cls=cls,
                            **{f'd{c}': np.minimum(dist[c], 999).astype('float16') for c in ALL_CLASSES})
        aoi = box(*b)
        feats = [{'type': 'Feature', 'geometry': mapping(g),
                  'properties': {'cls': r['cls'], 'cls_name': ALL_CLASSES[r['cls']], 'source': r['source']}}
                 for r in refs for g in [r['geom'].intersection(aoi.buffer(FETCH_BUFFER_M))] if not g.is_empty]
        save(out / f'{aid}_reference_epsg3301.geojson', {'type': 'FeatureCollection', 'features': feats})
        summary[aid] = {'positive_px': int((y == 1).sum()), 'ignore_px': int((y == -1).sum()),
                        'positive_by_class_px': {CLASSES[c]: int((cls == c).sum()) for c in CLASSES}}
        print(aid, summary[aid], flush=True)
    save(out / 'labels_summary.json', {'created_utc': now(), 'python_source_commit': commit(),
                                       'rules': 'subgrid.linear_v4_data.build_labels (v4, unchanged)', 'aois': summary})


# ---------- Sentinel-1 RTC ----------

def stac_search(collection, bbox, dt):
    body = {'collections': [collection], 'bbox': bbox, 'datetime': dt, 'limit': 250}
    feats, url = [], STAC
    while True:
        r = requests.post(url, json=body, timeout=120, headers=UA)
        r.raise_for_status()
        d = r.json()
        feats += d['features']
        nxt = [l for l in d.get('links', []) if l.get('rel') == 'next']
        if not nxt:
            return feats
        body = nxt[0].get('body', body)
        url = nxt[0]['href']


class Token:
    def __init__(self, collection):
        self.collection, self.value, self.t = collection, None, 0.0

    def __call__(self):
        if self.value is None or time.time() - self.t > 1800:
            self.value = requests.get(TOKEN.format(self.collection), timeout=60, headers=UA).json()['token']
            self.t = time.time()
        return self.value


def s1(args):
    """Per-AOI temporal statistics of RTC gamma0 (linear power) on a 5 m grid.

    For each pixel and polarisation: mean, median and 90th percentile over all scenes, and the
    number of valid scenes; also per orbit direction means. A 5 m nearest-neighbour grid keeps
    single bright 10 m pixels intact (no smoothing of point-like returns).
    """
    reg = load(OUT / 'aois.json')['aois']
    if args.only:
        reg = [a for a in reg if a['aoi_id'] in args.only.split(',')]
    tok = Token('sentinel-1-rtc')
    s1dir = OUT / 's1'
    s1dir.mkdir(parents=True, exist_ok=True)
    for a in reg:
        aid = a['aoi_id']
        dest = s1dir / f'{aid}.npz'
        if dest.exists():
            continue
        t0 = time.time()
        bb = transform_bounds('EPSG:3301', 'EPSG:4326', *a['bounds'])
        items = stac_search('sentinel-1-rtc', list(bb), args.date_range)
        items = sorted(items, key=lambda x: x['properties']['datetime'])
        t10 = Affine(*a['transform'])
        H, W = a['shape'][0] * 2, a['shape'][1] * 2
        grid = t10 * Affine.scale(0.5, 0.5)
        aoi_geom = box(*a['bounds'])

        def read(item):
            out = {}
            for pol in ('vv', 'vh'):
                href = item['assets'][pol]['href']
                dst = np.full((H, W), np.nan, 'float32')
                with rasterio.Env(GDAL_HTTP_MAX_RETRY='4', GDAL_HTTP_RETRY_DELAY='2'):
                    with rasterio.open(href + '?' + tok()) as src:
                        reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
                                  src_nodata=src.nodata if src.nodata is not None else 0, dst_transform=grid,
                                  dst_crs='EPSG:3301', dst_nodata=np.nan, resampling=Resampling.nearest)
                dst[dst <= 0] = np.nan
                out[pol] = dst
            return out

        keep, failures, stacks = [], [], {'vv': [], 'vh': []}
        footprints = [i for i in items if aoi_geom.intersects(box(*transform_bounds('EPSG:4326', 'EPSG:3301', *i['bbox'])))]
        with ThreadPoolExecutor(args.jobs) as ex:
            futs = {i['id']: ex.submit(read, i) for i in footprints}
            for i in footprints:
                try:
                    r = futs[i['id']].result()
                except Exception as e:  # noqa: BLE001
                    failures.append({'id': i['id'], 'error': f'{type(e).__name__}: {str(e)[:200]}'})
                    continue
                cover = float(np.isfinite(r['vv']).mean())
                if cover < 0.95:
                    failures.append({'id': i['id'], 'error': f'coverage {cover:.3f} < 0.95'})
                    continue
                keep.append(i)
                for pol in ('vv', 'vh'):
                    stacks[pol].append(r[pol])
        if not keep:
            print(aid, 'no S1 scenes', failures[:3], flush=True)
            continue
        res = {}
        asc = np.array([k['properties']['sat:orbit_state'] == 'ascending' for k in keep])
        for pol in ('vv', 'vh'):
            S = np.stack(stacks[pol])
            res[f'{pol}_mean'] = np.nanmean(S, 0).astype('float32')
            res[f'{pol}_median'] = np.nanmedian(S, 0).astype('float32')
            res[f'{pol}_p90'] = np.nanpercentile(S, 90, axis=0).astype('float32')
            res[f'{pol}_n'] = np.isfinite(S).sum(0).astype('int16')
            for name, m in (('asc', asc), ('desc', ~asc)):
                res[f'{pol}_mean_{name}'] = (np.nanmean(S[m], 0) if m.any() else np.full((H, W), np.nan)).astype('float32')
        np.savez_compressed(dest, transform=np.array(list(grid)[:6]), **res)
        man = {'aoi_id': aid, 'collection': 'sentinel-1-rtc', 'provider': STAC, 'date_range': args.date_range,
               'retrieved_utc': now(), 'grid': {'crs': 'EPSG:3301', 'transform': list(grid)[:6], 'shape': [H, W]},
               'resampling': 'nearest from native 10 m UTM; values are linear gamma0 (RTC), not dB',
               'n_scenes': len(keep), 'n_ascending': int(asc.sum()), 'n_descending': int((~asc).sum()),
               'items': [{'id': k['id'], 'datetime': k['properties']['datetime'],
                          'orbit_state': k['properties']['sat:orbit_state'],
                          'relative_orbit': k['properties']['sat:relative_orbit'],
                          'platform': k['properties']['platform'],
                          'assets': {p: k['assets'][p]['href'] for p in ('vv', 'vh')}} for k in keep],
               'failures': failures, 'sha256': sha(dest),
               'licence': 'Copernicus Sentinel data 2025, processed by Microsoft Planetary Computer (RTC)'}
        save(s1dir / f'{aid}_manifest.json', man)
        print(aid, len(keep), 'scenes', f'{time.time() - t0:.0f}s', 'failures', len(failures), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('registry')
    sub.add_parser('labels-se')
    p = sub.add_parser('s1')
    p.add_argument('--date-range', default='2025-06-01/2025-08-31')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--only', default='')
    a = ap.parse_args()
    {'registry': registry, 'labels-se': labels_se, 's1': s1}[a.cmd](a)


if __name__ == '__main__':
    main()
