"""Track B (v3) multi-AOI cohort selection and multi-year Sentinel-2 acquisition.

Subcommands:
  select-cohort   Select ~30 development AOIs across Estonia and ~10 held-out AOIs in
                  South-East Estonia (>= 25 km spatial buffer, >= 15 km spacing, zero
                  shared named lines, stratified across 35/110/350 kV and tree cover).
  acquire-cohort  Acquire 2020-2025 leaf-on Sentinel-2 L2A stacks, WorldCover 2021, and
                  OSM power/transport layers on each AOI's 10 m EPSG:3301 grid.
"""
import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from shapely.geometry import LineString, box, mapping
from shapely.ops import transform as shp_transform

from subgrid.corridor_data import (
    CLEAR_SCL,
    OSM_ATTR,
    S2_BANDS,
    SIGNER,
    STAC,
    TO_LL,
    TO_M,
    commit,
    fc,
    grid_for,
    load,
    now,
    overpass,
    read_window,
    save,
    sha,
    voltage_kv,
    worldcover_window,
    write_tif,
)

SIGNER_LOCK = threading.Lock()


def read_band_safe(href, grid, h, w, resampling, dtype):
    with SIGNER_LOCK:
        _ = SIGNER(href)
    return read_window(href, grid, h, w, resampling, dtype)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WIN = (2800.31, 1856.54)
YEARS = (2020, 2021, 2022, 2023, 2024, 2025)
MY_BANDS = ('B02', 'B03', 'B04', 'B05', 'B08', 'B8A', 'B11', 'B12')

EXISTING_DEV = [
    {
        'aoi_id': 'parnu',
        'run_dir': 'runs/corridor-train-parnu',
        's1_path': 'data/raw/s1-grd-parnu-20250801-20250930/composite/products.tif',
        'bounds': [533841.76, 6477730.43, 536642.07, 6479586.97],
    },
    {
        'aoi_id': 'alutaguse',
        'run_dir': 'runs/corridor-test-alutaguse',
        's1_path': 'data/raw/s1-grd-alutaguse-20250801-20250930/composite/products.tif',
        'bounds': [711473.15, 6549994.9, 714273.46, 6551851.44],
    },
    {
        'aoi_id': 'torva',
        'run_dir': 'runs/corridor-test2-torva',
        's1_path': 'data/raw/s1-grd-torva-20250801-20250930/composite/products.tif',
        'bounds': [599113.82, 6431111.49, 601914.13, 6432968.03],
    },
]

# Contiguous South-East Estonia holdout (Tartu / Põlva / Võru / Räpina).
SE_ZONE_BOUNDS = (635000.0, 6380000.0, 760000.0, 6495000.0)


def lines_ge_kv(raw_path, min_kv=35.0):
    out = []
    for e in load(raw_path)['elements']:
        if e['type'] != 'way' or len(e.get('geometry', [])) < 2:
            continue
        kv = voltage_kv(e.get('tags', {}))
        if kv is None or kv < min_kv:
            continue
        g = shp_transform(TO_M, LineString([(p['lon'], p['lat']) for p in e['geometry']]))
        out.append({'id': e['id'], 'kv': kv, 'name': e.get('tags', {}).get('name') or '', 'geom': g})
    return out


def describe_window(bounds, lines, tree):
    import shapely

    g = box(*bounds)
    idx = tree.query(g, predicate='intersects')
    parts = [(lines[i], lines[i]['geom'].intersection(g).length) for i in idx]
    parts = [(l, ln) for l, ln in parts if ln > 0]
    return {
        'hv_length_m': round(sum(ln for _, ln in parts), 1),
        'ways': sorted({l['id'] for l, _ in parts}),
        'names': sorted({l['name'] for l, _ in parts if l['name']}),
        'max_kv': max([l['kv'] for l, _ in parts], default=None),
        'min_kv': min([l['kv'] for l, _ in parts], default=None),
    }


def worldcover_stats(bounds):
    arr, _ = worldcover_window(bounds)
    valid = arr > 0
    if not valid.any():
        return {'tree_fraction': float('nan'), 'water_fraction': 1.0, 'built_fraction': 0.0}
    v = arr[valid]
    return {
        'tree_fraction': round(float((v == 10).mean()), 4),
        'water_fraction': round(float((v == 80).mean()), 4),
        'built_fraction': round(float((v == 50).mean()), 4),
        'valid_fraction': round(float(valid.mean()), 4),
    }


def _pick_diverse(pool, existing_boxes, min_spacing_m, target_n, rng, forbid_names=None):
    """Select spaced AOIs stratified across voltage classes and spatial spread."""
    chosen = []
    boxes = list(existing_boxes)
    forbid = set(forbid_names or ())

    # Bucket by max_kv to avoid picking only 110 kV lines.
    buckets = {
        330.0: [c for c in pool if (c['max_kv'] or 0) >= 220],
        110.0: [c for c in pool if 80 <= (c['max_kv'] or 0) < 220],
        35.0: [c for c in pool if (c['max_kv'] or 0) < 80],
    }
    for b in buckets.values():
        rng.shuffle(b)
    order_kv = [330.0, 110.0, 35.0]
    ki = 0
    exhausted = set()

    while len(chosen) < target_n and len(exhausted) < len(order_kv):
        kv_key = order_kv[ki % len(order_kv)]
        ki += 1
        bucket = buckets[kv_key]
        picked = False
        while bucket:
            cand = bucket.pop()
            if forbid & set(cand['names']):
                continue
            g = box(*cand['bounds'])
            if any(g.distance(eb) < min_spacing_m for eb in boxes):
                continue
            try:
                wc = worldcover_stats(cand['bounds'])
            except Exception:
                continue
            if not (0.25 <= wc['tree_fraction'] <= 0.92 and wc['water_fraction'] < 0.20 and wc['valid_fraction'] > 0.95):
                continue
            cand.update(wc)
            chosen.append(cand)
            boxes.append(g)
            picked = True
            break
        if not picked:
            exhausted.add(kv_key)
    return chosen


def select_cohort(args):
    import shapely

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = lines_ge_kv(Path(args.lines) / 'overpass_lines.json', min_kv=35.0)
    tree = shapely.STRtree([l['geom'] for l in lines])
    se_zone = box(*SE_ZONE_BOUNDS)
    W, H = DEFAULT_WIN

    dev_entries = []
    all_boxes = []
    dev_names = set()
    for ex in EXISTING_DEV:
        info = describe_window(ex['bounds'], lines, tree)
        wc = worldcover_stats(ex['bounds'])
        dev_entries.append({**ex, 'split': 'dev', 'existing': True, **info, **wc})
        all_boxes.append(box(*ex['bounds']))
        dev_names.update(info['names'])

    # Build candidate pool along >= 35 kV lines.
    cands = []
    for l in lines:
        for d in np.arange(500.0, l['geom'].length, args.step):
            p = l['geom'].interpolate(d)
            b = [round(p.x - W / 2, 2), round(p.y - H / 2, 2), round(p.x + W / 2, 2), round(p.y + H / 2, 2)]
            g = box(*b)
            if any(g.distance(eb) < args.min_spacing for eb in all_boxes):
                continue
            info = describe_window(b, lines, tree)
            if info['hv_length_m'] < args.min_line_m:
                continue
            cands.append({'bounds': b, 'cx': round(p.x, 1), 'cy': round(p.y, 1), 'seed_way': l['id'], **info})

    se_pool = [c for c in cands if c['cx'] >= SE_ZONE_BOUNDS[0] and c['cy'] <= SE_ZONE_BOUNDS[3]]
    rng = np.random.default_rng(args.seed)
    test_chosen = _pick_diverse(se_pool, all_boxes, args.min_spacing, args.n_test, rng, forbid_names=dev_names)
    test_names = set(n for c in test_chosen for n in c['names'])
    test_boxes = [box(*c['bounds']) for c in test_chosen]

    dev_pool = [c for c in cands if box(*c['bounds']).distance(se_zone) >= args.holdout_buffer]
    new_dev = _pick_diverse(
        dev_pool,
        all_boxes + test_boxes,
        args.min_spacing,
        max(0, args.n_dev - len(dev_entries)),
        rng,
        forbid_names=test_names,
    )

    for i, c in enumerate(new_dev, 1):
        c['aoi_id'] = f'dev_{i:02d}'
        c['split'] = 'dev'
        c['existing'] = False
        dev_entries.append(c)

    test_entries = []
    for i, c in enumerate(test_chosen, 1):
        c['aoi_id'] = f'test_se_{i:02d}'
        c['split'] = 'test_se'
        c['existing'] = False
        test_entries.append(c)

    # Assign 5 spatial cluster folds inside dev (by x-coordinate quantiles across AOI centres).
    dev_xs = np.array([0.5 * (d['bounds'][0] + d['bounds'][2]) for d in dev_entries])
    q_edges = np.quantile(dev_xs, np.linspace(0, 1, 6))
    for d, x in zip(dev_entries, dev_xs):
        fold = int(np.searchsorted(q_edges[1:-1], x, side='right'))
        d['dev_fold'] = fold

    # Compute minimum cross-split distance for auditability.
    min_cross_km = min(
        box(*d['bounds']).distance(box(*t['bounds'])) / 1000.0
        for d in dev_entries
        for t in test_entries
    )
    shared_names = sorted(
        {n for d in dev_entries for n in d['names']} & {n for t in test_entries for n in t['names']}
    )

    doc = {
        'created_utc': now(),
        'python_source_commit': commit(),
        'command': 'python -m subgrid.corridor_v3_data ' + ' '.join(sys.argv[1:]),
        'lines_source': str(Path(args.lines) / 'overpass_lines.json'),
        'lines_sha256': sha(Path(args.lines) / 'overpass_lines.json'),
        'criteria': {
            'se_holdout_zone_epsg3301': list(SE_ZONE_BOUNDS),
            'holdout_buffer_m': args.holdout_buffer,
            'min_spacing_m': args.min_spacing,
            'min_line_m': args.min_line_m,
            'tree_fraction_range': [0.25, 0.92],
            'max_water_fraction': 0.20,
            'seed': args.seed,
        },
        'audit': {
            'n_dev': len(dev_entries),
            'n_test': len(test_entries),
            'min_dev_to_test_distance_km': round(min_cross_km, 2),
            'shared_named_lines_between_dev_and_test': shared_names,
        },
        'aois': dev_entries + test_entries,
    }
    save(out, doc)
    print(json.dumps(doc['audit'], indent=2))


def stac_s2_search(ll_bounds, years):
    """Fetch leaf-on low-cloud S2 L2A candidates across all target years in one STAC search."""
    body = {
        'collections': ['sentinel-2-l2a'],
        'bbox': list(ll_bounds),
        'datetime': f'{min(years)}-05-15T00:00:00Z/{max(years)}-09-25T23:59:59Z',
        'query': {'eo:cloud_cover': {'lt': 35}},
        'limit': 250,
    }
    pages, url = [], STAC + '/search'
    out = []
    while url:
        for attempt in range(4):
            try:
                r = requests.post(url, json=body, timeout=60)
                r.raise_for_status()
                page = r.json()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(3 * 2 ** attempt)
        out.extend(page.get('features', []))
        nxt = [l for l in page.get('links', []) if l.get('rel') == 'next']
        url, body = (nxt[0]['href'], nxt[0].get('body', body)) if nxt else (None, None)
    return out


def pick_best_year_item(features, year, grid, h, w):
    target = datetime(year, 7, 25)
    cands = []
    for f in features:
        dt_str = f['properties']['datetime'][:10]
        dt = datetime.fromisoformat(dt_str)
        if dt.year != year:
            continue
        if not (datetime(year, 5, 15) <= dt <= datetime(year, 9, 25)):
            continue
        cands.append((f['properties'].get('eo:cloud_cover', 100.0), abs((dt - target).days), f))
    cands.sort(key=lambda x: (x[0], x[1]))
    best = None
    best_score = (-1.0, -999)
    for _, days, f in cands[:5]:
        try:
            scl, _ = read_window(f['assets']['SCL']['href'], grid, h, w, Resampling.nearest, 'uint8')
            cf = float(np.isin(scl, CLEAR_SCL).mean())
            sc = (round(cf, 3), -days)
            if sc > best_score:
                best_score = sc
                best = (f, scl, cf)
            if cf >= 0.995:
                break
        except Exception:
            continue
    return best


def acquire_aoi(entry, base_dir, years=YEARS, skip_osm=False):
    run = Path(base_dir) / entry['aoi_id']
    run.mkdir(parents=True, exist_ok=True)
    bounds = [float(x) for x in entry['bounds']]
    aoi = box(*bounds)
    grid, h, w = grid_for(bounds)
    ll = shp_transform(TO_LL, aoi).bounds

    manifest_path = run / 'manifest.json'
    m = load(manifest_path) if manifest_path.exists() else {'layers': {}, 'failures': {}}
    m.update({
        'aoi_id': entry['aoi_id'],
        'split': entry['split'],
        'purpose': entry['split'],
        'name': entry['aoi_id'],
        'crs': 'EPSG:3301',
        'aoi_bounds': bounds,
        'grid': {'crs': 'EPSG:3301', 'transform': list(grid)[:6], 'width': w, 'height': h, 'pixel_size_m': 10},
        'updated_utc': now(),
    })

    if not (run / 'aoi.geojson').exists():
        save(
            run / 'aoi.geojson',
            fc([
                {
                    'type': 'Feature',
                    'geometry': mapping(shp_transform(TO_LL, aoi)),
                    'properties': {'version': f"{entry['aoi_id']} rectangle EPSG:3301", 'bounds_epsg3301': bounds},
                }
            ]),
        )

    # Reuse existing 2025 assets if this is one of the 3 initial AOIs.
    if entry.get('run_dir'):
        src_run = ROOT / entry['run_dir']
        for fname in ('s2.tif', 'SCL.tif', 'B08.tif', 'worldcover.tif', 'axis.geojson'):
            if (src_run / fname).exists() and not (run / fname).exists():
                shutil.copy2(src_run / fname, run / fname)
        if (src_run / 'osm').exists() and not (run / 'osm').exists():
            shutil.copytree(src_run / 'osm', run / 'osm')
        if (src_run / 'manifest.json').exists() and 'sentinel2' not in m['layers']:
            sm = load(src_run / 'manifest.json')
            for k in ('sentinel2', 'worldcover', 'osm'):
                if k in sm.get('layers', {}):
                    m['layers'][k] = sm['layers'][k]

    # WorldCover
    if not (run / 'worldcover.tif').exists():
        wc, metas = worldcover_window(bounds)
        write_tif(run / 'worldcover.tif', wc, grid, desc='ESA WorldCover 2021 class')
        m['layers']['worldcover'] = {
            'status': 'success',
            'product': 'ESA WorldCover 10 m 2021 v200',
            'items': metas,
            'retrieved_utc': now(),
        }

    # OSM power & transport
    osm_dir = run / 'osm'
    if not skip_osm and not ((osm_dir / 'overpass_power.json').exists() and (osm_dir / 'overpass_transport.json').exists()):
        e = aoi.buffer(1500.0).bounds
        el = shp_transform(TO_LL, box(*e)).bounds
        bb = f'{ll[1]},{ll[0]},{ll[3]},{ll[2]}'
        ebb = f'{el[1]},{el[0]},{el[3]},{el[2]}'
        qp = (
            f'[out:json][timeout:180];way["power"~"^(line|minor_line|cable)$"]({bb})->.w;'
            f'(.w;node(w.w)({ebb});node["power"~"^(tower|pole)$"]({bb}););out meta;'
        )
        qt = f'[out:json][timeout:180];(way["highway"]({bb});way["railway"]({bb}););out tags geom;'
        osm_dir.mkdir(exist_ok=True)
        info = {}
        for name, q in [('power', qp), ('transport', qt)]:
            if (osm_dir / f'overpass_{name}.json').exists():
                continue
            url, raw, failures = overpass(q)
            (osm_dir / f'{name}.ql').write_text(q + '\n')
            (osm_dir / f'overpass_{name}.json').write_bytes(raw)
            info[name] = {
                'provider': url,
                'timestamp_osm_base': json.loads(raw)['osm3s'].get('timestamp_osm_base'),
                'failures': failures,
                'sha256': sha(osm_dir / f'overpass_{name}.json'),
            }
            time.sleep(1.0)
        m['layers']['osm'] = {'status': 'success', **info, 'retrieved_utc': now(), 'attribution': OSM_ATTR}

    # Sentinel-2 multi-year stack (2020-2025) + 2025 full 10-band s2.tif
    my_path = run / 's2_multiyear.npz'
    if not (my_path.exists() and (run / 's2.tif').exists()):
        feats = stac_s2_search(ll, years)
        dn_stack = np.zeros((len(years), len(MY_BANDS), h, w), dtype='uint16')
        scl_stack = np.zeros((len(years), h, w), dtype='uint8')
        offsets = np.zeros(len(years), dtype='int16')
        my_meta = []

        # If 2025 s2.tif already exists (the 3 existing AOIs), reuse its 2025 bands.
        existing_2025 = (run / 's2.tif').exists() and (run / 'SCL.tif').exists() and 'sentinel2' in m.get('layers', {})
        for yi, yr in enumerate(years):
            if yr == 2025 and existing_2025:
                with rasterio.open(run / 's2.tif') as src:
                    names25 = list(src.descriptions)
                    arr25 = src.read()
                for bi, b in enumerate(MY_BANDS):
                    dn_stack[yi, bi] = arr25[names25.index(b)]
                with rasterio.open(run / 'SCL.tif') as src:
                    scl_stack[yi] = src.read(1)
                off = int(m['layers']['sentinel2']['boa_offset'])
                offsets[yi] = off
                my_meta.append({'year': 2025, 'item_id': m['layers']['sentinel2']['item_id'], 'reused': True})
                continue

            picked = pick_best_year_item(feats, yr, grid, h, w)
            if picked is None:
                my_meta.append({'year': yr, 'item_id': None, 'clear_fraction': 0.0})
                continue
            item, scl, cf = picked
            baseline = item['properties'].get('s2:processing_baseline')
            off = -1000 if baseline and float(baseline) >= 4 else 0
            offsets[yi] = off
            scl_stack[yi] = scl
            bands_to_read = list(S2_BANDS) if (yr == 2025 and not (run / 's2.tif').exists()) else list(MY_BANDS)
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {b: pool.submit(read_band_safe, item['assets'][b]['href'], grid, h, w, Resampling.bilinear, 'uint16') for b in bands_to_read}
                band_arrays = {b: fut.result()[0] for b, fut in futs.items()}
            for bi, b in enumerate(MY_BANDS):
                dn_stack[yi, bi] = band_arrays[b]
            if yr == 2025 and not (run / 's2.tif').exists():
                with rasterio.open(
                    run / 's2.tif', 'w', driver='GTiff', height=h, width=w, count=len(S2_BANDS),
                    dtype='uint16', crs='EPSG:3301', transform=grid, nodata=0, compress='deflate',
                ) as dst:
                    for k, b in enumerate(S2_BANDS, 1):
                        dst.write(band_arrays[b], k)
                        dst.set_band_description(k, b)
                write_tif(run / 'SCL.tif', scl, grid, desc='SCL')
                write_tif(run / 'B08.tif', band_arrays['B08'], grid, desc='B08')
                m['layers']['sentinel2'] = {
                    'status': 'success',
                    'item_id': item['id'],
                    'acquisition_datetime': item['properties']['datetime'],
                    'processing_baseline': baseline,
                    'boa_offset': off,
                }
            my_meta.append({
                'year': yr,
                'item_id': item['id'],
                'datetime': item['properties']['datetime'],
                'boa_offset': off,
                'aoi_clear_fraction': round(cf, 4),
            })

        np.savez_compressed(
            my_path,
            years=np.array(years, dtype='int16'),
            bands=np.array(MY_BANDS),
            dn=dn_stack,
            scl=scl_stack,
            boa_offsets=offsets,
        )
        m['layers']['sentinel2_multiyear'] = {
            'status': 'success',
            'years': list(years),
            'bands': list(MY_BANDS),
            'items': my_meta,
            'retrieved_utc': now(),
        }

    m['files'] = {
        str(p.relative_to(run)): {'sha256': sha(p), 'bytes': p.stat().st_size}
        for p in sorted(run.rglob('*'))
        if p.is_file() and p.name != 'manifest.json'
    }
    save(manifest_path, m)
    return run


def acquire_cohort(args):
    doc = load(args.cohort)
    aois = doc['aois']
    if args.split:
        aois = [a for a in aois if a['split'] == args.split]
    if args.limit:
        aois = aois[: args.limit]
    t0 = time.time()
    failed = []
    for i, entry in enumerate(aois, 1):
        t_a = time.time()
        try:
            run = acquire_aoi(entry, args.out, skip_osm=args.skip_osm)
        except SystemExit as exc:
            if not str(exc).startswith('All Overpass endpoints failed:'):
                raise
            failed.append(entry['aoi_id'])
            print(f"[{i}/{len(aois)}] {entry['aoi_id']} failed: {exc}", file=sys.stderr, flush=True)
            continue
        print(f"[{i}/{len(aois)}] {entry['aoi_id']} ({entry['split']}) done in {time.time() - t_a:.1f}s -> {run}", flush=True)
    if failed:
        raise SystemExit(f"Acquisition incomplete; retry failed AOIs: {', '.join(failed)}")
    print(f'Cohort acquisition complete in {time.time() - t0:.1f}s')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('select-cohort')
    s.add_argument('--lines', default='data/raw/osm-power-lines-estonia-20261208')
    s.add_argument('--out', default='runs/corridor-v3/cohort.json')
    s.add_argument('--n-dev', type=int, default=30)
    s.add_argument('--n-test', type=int, default=10)
    s.add_argument('--min-spacing', type=float, default=15000.0)
    s.add_argument('--holdout-buffer', type=float, default=25000.0)
    s.add_argument('--min-line-m', type=float, default=1200.0)
    s.add_argument('--step', type=float, default=2000.0)
    s.add_argument('--seed', type=int, default=20261209)
    s.set_defaults(func=select_cohort)

    a = sub.add_parser('acquire-cohort')
    a.add_argument('--cohort', default='runs/corridor-v3/cohort.json')
    a.add_argument('--out', default='runs/corridor-v3/aois')
    a.add_argument('--split', choices=['dev', 'test_se'])
    a.add_argument('--limit', type=int)
    a.add_argument('--skip-osm', action='store_true')
    a.set_defaults(func=acquire_cohort)

    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
