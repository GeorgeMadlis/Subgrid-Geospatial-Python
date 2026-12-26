"""Stage 1 of the within-season Sentinel-2 series: scene classification (SCL) first, coverage before imagery.

Design: 04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md#stage-1-acquisition-within-the-29-development-areas
in the research vault. Record: tasks/Temporal-Stage1.md.

Commands (run from the repository root, each into a new directory)
  masks  --out DIR    query Planetary Computer sentinel-2-l2a for every scene intersecting each of the 29
                      development areas, 1 May-31 August 2025, with no cloud filter; read each granule's SCL
                      onto the area's fixed 10 m EPSG:3301 grid and save the windows and item metadata
  report --run DIR    one observation per day, valid days per cell, partly cloudy days and the four-day rule
  bands  --run DIR --out DIR   B02, B03, B04 and B08 of every granule that supplies a valid cell to a primary-window
                      day; invalid source pixels (SCL outside 4-7 or DN 0) masked on the native grid before
                      bilinear resampling; validity rechecked with DN > 0 in all four bands
  register --run DIR --bands DIR   training areas only: shift of each day's B08 against the median of the other
                      days, on overlapping valid cells (descriptive; no day is rejected here)

No model is fitted and no span, label or score is used. Every rule below is fixed before the run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
import requests
import shapely
from shapely.geometry import box

from subgrid.corridor_data import STAC, TO_LL, UA, commit, load, now, save, sha
from subgrid.jepa_wp0 import areas

ROOT = Path(__file__).resolve().parent.parent
WP0 = ROOT / 'runs' / 'jepa-wp0-20261225'
WP0_MANIFEST_SHA256 = 'e71acba27324ae22d7fa6861605224e23051d68ffea7b5124978a420fcb3baea'

RULES = {
    'collection': 'sentinel-2-l2a (Microsoft Planetary Computer STAC), no eo:cloud_cover filter',
    'search': 'every item whose footprint intersects the area rectangle in OGC:CRS84',
    'acquired_window': ['2025-05-01', '2025-08-31'],
    'windows': {'primary': ['2025-05-01', '2025-08-31'], 'sensitivity_june': ['2025-06-01', '2025-06-30']},
    'deduplicate': 'items with the same platform, sensing time and MGRS tile: keep the latest s2:generation_time',
    'grid': 'each area\'s WP0 10 m EPSG:3301 grid (runs/moss-las/aois.json transform and shape)',
    'scl_resampling': 'nearest, source nodata 0, destination fill 0 (no data)',
    'day': 'UTC acquisition date; one observation per day per cell',
    'same_day_rule': 'per cell, the first of that day\'s granules in (sensing time, tile) order with SCL 4-7; '
                     'if none, the first with SCL != 0; otherwise 0',
    'classes': {'no_data': [0], 'defective': [1], 'dark_or_topographic_shadow': [2], 'cloud_shadow': [3],
                'valid': [4, 5, 6, 7], 'uncertain_7': [7], 'cloud_or_cirrus': [8, 9, 10], 'snow': [11]},
    'valid_day': 'SCL in 4-7 on the day composite (upper bound: band DN > 0 is checked when bands are read); '
                 'repeated with 4-6 only',
    'partly_cloudy_day': 'no cell without data, at least one valid cell, and > 10% of cells in SCL 8-10; '
                         'the day of the archived reference acquisition is excluded',
    'four_day_rule': 'median valid days per cell >= 4 in every training and inner-validation area, for the full '
                     'series and separately for the partly cloudy subset; outer areas are reported, not gated',
    'cells': 'all cells of the area grid',
    'retries': 'each window read is tried 4 times; a failure is recorded, never filled',
    'bands': {'read': ['B02', 'B03', 'B04', 'B08'],
              'granules': 'those supplying at least one SCL 4-7 cell to a primary-window day composite',
              'native_mask': 'on the native 10 m tile grid, DN set to nodata 0 where the 20 m SCL (repeated 2 x 2) '
                             'is outside 4-7; then bilinear reprojection with source nodata 0',
              'valid': 'SCL 4-7 on the day composite and DN > 0 in all four bands from the same granule',
              'offset': 'processing baseline >= 04.00: reflectance = (DN - 1000) / 10000, as recorded per item'},
    'registration': {'areas': 'training partition only',
                     'band': 'B08 reflectance on the day composite',
                     'reference': 'per-cell median of the other primary-window days\' valid B08 (leave one out)',
                     'method': 'skimage phase_cross_correlation; days with >= 90% valid cells: invalid filled with '
                               'the reference, upsample 10 (0.1 cell); others with >= 20% valid: masked, '
                               'whole cells; < 20% valid: not estimated',
                     'reading': 'descriptive only; any rejection rule is frozen with the stage 2 protocol'},
}
VALID = (4, 5, 6, 7)
CLOUD = (8, 9, 10)
NONE = 65535
_lock = threading.Lock()
_tokens: dict[str, tuple[str, float]] = {}


# ---------- catalogue ----------

def post(url, body):
    err = None
    for i in range(5):
        try:
            r = requests.post(url, json=body, timeout=90, headers=UA)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            err = e
            time.sleep(3 * 2 ** i)
    raise RuntimeError(str(err))


def search(ll_bounds, start, end):
    body = {'collections': ['sentinel-2-l2a'], 'bbox': list(ll_bounds),
            'datetime': f'{start}T00:00:00Z/{end}T23:59:59Z', 'limit': 250}
    url, out = STAC + '/search', []
    while url:
        page = post(url, body)
        out.extend(page.get('features', []))
        nxt = [link for link in page.get('links', []) if link.get('rel') == 'next']
        url, body = (nxt[0]['href'], nxt[0].get('body', body)) if nxt else (None, None)
    return out


def item_record(f):
    p = f['properties']
    return {'id': f['id'], 'datetime': p['datetime'], 'platform': p.get('platform'),
            'relative_orbit': p.get('sat:relative_orbit'), 'tile': p.get('s2:mgrs_tile'),
            'processing_baseline': p.get('s2:processing_baseline'), 'generation_time': p.get('s2:generation_time'),
            'scene_cloud_percent': p.get('eo:cloud_cover'), 'scl_href': f['assets']['SCL']['href']}


def deduplicate(records):
    """Keep the latest generation of each (platform, sensing time, tile). Returns kept, dropped."""
    groups = defaultdict(list)
    for r in records:
        groups[(r['platform'], r['datetime'], r['tile'])].append(r)
    kept, dropped = [], []
    for g in groups.values():
        g = sorted(g, key=lambda r: (r['generation_time'] or '', r['id']))
        kept.append(g[-1])
        dropped.extend(g[:-1])
    return sorted(kept, key=lambda r: (r['datetime'], r['tile'], r['id'])), dropped


# ---------- reading ----------

def signed(href):
    with _lock:
        tok, t = _tokens.get('sentinel-2-l2a', (None, 0.0))
        if tok is None or time.time() - t > 1800:
            r = requests.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a',
                             timeout=60, headers=UA)
            r.raise_for_status()
            tok = r.json()['token']
            _tokens['sentinel-2-l2a'] = (tok, time.time())
    return href + '?' + tok


def read_scl(href, transform, shape):
    err = None
    for i in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='3',
                              GDAL_HTTP_RETRY_DELAY='2'):
                with rasterio.open(signed(href)) as src:
                    dest = np.zeros(shape, np.uint8)
                    reproject(source=rasterio.band(src, 1), destination=dest, src_transform=src.transform,
                              src_crs=src.crs, src_nodata=0, dst_transform=transform, dst_crs='EPSG:3301',
                              dst_nodata=0, resampling=Resampling.nearest)
                    return dest, {'native_crs': str(src.crs), 'native_resolution': list(src.res)}
        except Exception as e:               # network and decoding errors are retried, then recorded
            err = e
            time.sleep(2 * 2 ** i)
    raise RuntimeError(str(err)[:300])


def masks(out):
    if sha(WP0 / 'split_manifest.json') != WP0_MANIFEST_SHA256:
        raise SystemExit('WP0 manifest differs from the frozen version')
    part = load(WP0 / 'split_manifest.json')['partition_of_area']
    by_id = {a['aoi_id']: a for a in areas()}
    out.mkdir(parents=True, exist_ok=False)
    start, end = RULES['acquired_window']
    manifest = {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__), 'rules': RULES,
                'catalogue': STAC, 'wp0_manifest_sha256': WP0_MANIFEST_SHA256, 'areas': {}}
    for aid in sorted(part):
        a = by_id[aid]
        transform, shape = Affine(*a['transform']), tuple(a['shape'])
        ll = shapely.transform(box(*a['bounds']), lambda c: np.column_stack(TO_LL(c[:, 0], c[:, 1]))).bounds
        feats = search(ll, start, end)
        kept, dropped = deduplicate([item_record(f) for f in feats])

        def job(r):
            try:
                arr, meta = read_scl(r['scl_href'], transform, shape)
                return arr, {**meta, 'status': 'ok', 'window_sha256': hashlib.sha256(arr.tobytes()).hexdigest()}
            except RuntimeError as e:
                return np.zeros(shape, np.uint8), {'status': 'failed', 'error': str(e)}

        t0 = time.time()
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(job, kept))
        stack = np.stack([r[0] for r in res]) if res else np.zeros((0, *shape), np.uint8)
        for r, (_, meta) in zip(kept, res):
            r.update(meta)
        np.savez_compressed(out / f'scl_{aid}.npz', scl=stack)
        ref = load(Path(a['dir']) / 'manifest.json')['layers']['sentinel2']['item_id']
        manifest['areas'][aid] = {'partition': part[aid], 'transform': a['transform'], 'shape': list(shape),
                                  'reference_item': ref, 'items_found': len(feats), 'items': kept,
                                  'dropped_duplicates': [d['id'] for d in dropped],
                                  'failed_reads': sum(r['status'] == 'failed' for r in kept),
                                  'file_sha256': sha(out / f'scl_{aid}.npz')}
        save(out / 'manifest.json', manifest)
        print(aid, part[aid], 'found', len(feats), 'kept', len(kept), 'failed',
              manifest['areas'][aid]['failed_reads'], f'{time.time() - t0:.0f}s', flush=True)


# ---------- composition and counts ----------

def compose_days(stack, items):
    """(G, H, W) granule SCL windows -> day list, (D, H, W) composite SCL and source index (NONE = no granule)."""
    days = defaultdict(list)
    for g, r in enumerate(items):
        if r.get('status', 'ok') == 'ok':
            days[r['datetime'][:10]].append(g)
    names = sorted(days)
    comp = np.zeros((len(names), *stack.shape[1:]), np.uint8)
    src = np.full(comp.shape, NONE, np.uint16)
    for d, day in enumerate(names):
        order = sorted(days[day], key=lambda g: (items[g]['datetime'], items[g]['tile'], items[g]['id']))
        for want_valid in (True, False):
            for g in order:
                s = stack[g]
                ok = np.isin(s, VALID) if want_valid else (s != 0)
                take = ok & (src[d] == NONE)
                comp[d][take] = s[take]
                src[d][take] = g
    return names, comp, src


def in_window(names, window):
    lo, hi = (date.fromisoformat(x) for x in window)
    return np.array([lo <= date.fromisoformat(n) <= hi for n in names], bool)


def partly_cloudy(comp, names, ref_day):
    """Days with full data coverage, some valid ground and > 10% of cells in SCL 8-10, excluding the reference day."""
    flags = []
    for d, day in enumerate(names):
        s = comp[d]
        flags.append(bool((s != 0).all() and np.isin(s, VALID).any() and np.isin(s, CLOUD).mean() > 0.10
                          and day != ref_day))
    return np.array(flags, bool)


def cell_stats(counts):
    v = counts.ravel()
    return {'median': float(np.median(v)), 'p25': float(np.percentile(v, 25)), 'p75': float(np.percentile(v, 75)),
            'min': int(v.min()), 'max': int(v.max()), 'zero_fraction': float((v == 0).mean())}


def area_report(stack, items, ref_item, windows):
    names, comp, src = compose_days(stack, items)
    ref_day = None
    for r in items:
        if r['id'] == ref_item:
            ref_day = r['datetime'][:10]
    out = {'reference_day': ref_day, 'days': {}}
    for d, day in enumerate(names):
        s = comp[d]
        c = Counter(s.ravel().tolist())
        frac = {k: sum(c.get(v, 0) for v in vals) / s.size for k, vals in RULES['classes'].items()}
        out['days'][day] = {**{k: round(v, 5) for k, v in frac.items()},
                            'granules': sorted({items[g]['id'] for g in np.unique(src[d]) if g != NONE})}
    cloudy = partly_cloudy(comp, names, ref_day)
    out['windows'] = {}
    for wname, window in windows.items():
        w = in_window(names, window)
        wv = {}
        for label, cls in (('valid_4_7', VALID), ('valid_4_6', (4, 5, 6))):
            ok = np.isin(comp[w], cls)
            wv[label] = cell_stats(ok.sum(0))
            okc = np.isin(comp[w & cloudy], cls)
            wv[f'{label}_partly_cloudy'] = cell_stats(okc.sum(0)) if okc.shape[0] else cell_stats(
                np.zeros(comp.shape[1:], int))
        anyday = (comp[w] != 0).any(axis=(1, 2))
        full = (comp[w] != 0).all(axis=(1, 2))
        valid_frac = np.isin(comp[w], VALID).mean(axis=(1, 2))
        best = None
        if w.any():
            wd = [n for n, k in zip(names, w) if k]
            best = wd[int(np.argmax(valid_frac))]          # argmax keeps the earliest day on ties
        out['windows'][wname] = {
            'days_with_any_data': int(anyday.sum()), 'days_full_coverage': int(full.sum()),
            'partly_cloudy_days': int((w & cloudy).sum()),
            'partly_cloudy_dates': [n for n, k in zip(names, w & cloudy) if k],
            'best_day': best, 'best_day_valid_fraction': float(valid_frac.max()) if w.any() else 0.0,
            'snow_cell_days': int((comp[w] == 11).sum()),
            'cells': wv,
        }
    return out


def report(run):
    m = load(run / 'manifest.json')
    if m['source_sha256'] != sha(__file__):
        print('note: source changed since the masks run; rules recorded in the manifest apply')
    rows = {}
    for aid, a in m['areas'].items():
        if sha(run / f'scl_{aid}.npz') != a['file_sha256']:
            raise SystemExit(f'SCL file changed: {aid}')
        stack = np.load(run / f'scl_{aid}.npz')['scl']
        rows[aid] = {'partition': a['partition'], 'items_kept': len(a['items']),
                     'failed_reads': a['failed_reads'], **area_report(stack, a['items'], a['reference_item'],
                                                                      RULES['windows'])}
    rule = {}
    for wname in RULES['windows']:
        for series in ('valid_4_7', 'valid_4_7_partly_cloudy', 'valid_4_6', 'valid_4_6_partly_cloudy'):
            gated = {aid: r['windows'][wname]['cells'][series]['median'] for aid, r in rows.items()
                     if r['partition'] in ('train', 'inner_val')}
            failing = sorted(aid for aid, v in gated.items() if v < 4)
            rule[f'{wname}/{series}'] = {'met': not failing, 'failing_areas': failing,
                                         'min_median': min(gated.values())}
    save(run / 'report.json', {'created_utc': now(), 'source_sha256': sha(__file__),
                               'manifest_sha256': sha(run / 'manifest.json'), 'rules': RULES,
                               'four_day_rule': rule, 'areas': rows})
    for k, v in rule.items():
        print(f'{k:45s} met={v["met"]} min median={v["min_median"]:.1f} failing={v["failing_areas"]}')


# ---------- bands ----------

BANDS = ('B02', 'B03', 'B04', 'B08')


def band_href(scl_href, band):
    out = scl_href.replace('/R20m/', '/R10m/').replace('_SCL_20m.tif', f'_{band}_10m.tif')
    if out == scl_href or f'_{band}_10m.tif' not in out:
        raise ValueError('Unexpected SCL asset path')
    return out


def read_bands(scl_href, transform, shape):
    """(4, H, W) uint16 DN on the area grid, masked on the native grid before bilinear resampling."""
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds
    err = None
    for i in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='3',
                              GDAL_HTTP_RETRY_DELAY='2'):
                with rasterio.open(signed(scl_href)) as s:
                    b = array_bounds(shape[0], shape[1], transform)
                    sb = transform_bounds('EPSG:3301', s.crs, *b, densify_pts=21)
                    win = from_bounds(sb[0] - 60, sb[1] - 60, sb[2] + 60, sb[3] + 60, s.transform)
                    win = win.round_offsets().round_lengths()
                    scl = s.read(1, window=win, boundless=True, fill_value=0)
                    crs, t20 = s.crs, s.window_transform(win)
                ok = np.isin(np.repeat(np.repeat(scl, 2, 0), 2, 1), VALID)
                out = np.zeros((len(BANDS), *shape), np.uint16)
                for k, band in enumerate(BANDS):
                    with rasterio.open(signed(band_href(scl_href, band))) as src:
                        if src.crs != crs or abs(src.transform.a * 2 - t20.a) > 1e-6:
                            raise ValueError('Band grid does not nest in the SCL grid')
                        w10 = Window(win.col_off * 2, win.row_off * 2, win.width * 2, win.height * 2)
                        t10 = src.window_transform(w10)
                        if abs(t10.c - t20.c) > 1e-6 or abs(t10.f - t20.f) > 1e-6:
                            raise ValueError('Band origin differs from the SCL origin')
                        dn = src.read(1, window=w10, boundless=True, fill_value=0)
                    dn[~ok] = 0
                    reproject(source=dn, destination=out[k], src_transform=t10, src_crs=crs, src_nodata=0,
                              dst_transform=transform, dst_crs='EPSG:3301', dst_nodata=0,
                              resampling=Resampling.bilinear)
                return out
        except Exception as e:               # network and decoding errors are retried, then recorded
            err = e
            time.sleep(2 * 2 ** i)
    raise RuntimeError(str(err)[:300])


def contributing(stack, items, window):
    names, comp, src = compose_days(stack, items)
    w = in_window(names, window)
    used = set()
    for d in np.flatnonzero(w):
        sel = np.isin(comp[d], VALID)
        used.update(int(g) for g in np.unique(src[d][sel]))
    return sorted(used)


def bands(run, out):
    m = load(run / 'manifest.json')
    out.mkdir(parents=True, exist_ok=False)
    rec = {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
           'masks_manifest_sha256': sha(run / 'manifest.json'), 'rules': RULES['bands'], 'areas': {}}
    for aid, a in m['areas'].items():
        stack = np.load(run / f'scl_{aid}.npz')['scl']
        transform, shape = Affine(*a['transform']), tuple(a['shape'])
        used = contributing(stack, a['items'], RULES['windows']['primary'])

        def job(g):
            try:
                return read_bands(a['items'][g]['scl_href'], transform, shape), None
            except (RuntimeError, ValueError) as e:
                return np.zeros((len(BANDS), *shape), np.uint16), str(e)[:300]

        t0 = time.time()
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(job, used))
        dn = np.stack([r[0] for r in res]) if res else np.zeros((0, len(BANDS), *shape), np.uint16)
        np.savez_compressed(out / f'bands_{aid}.npz', dn=dn, granule=np.array(used, np.int32))
        rec['areas'][aid] = {'granules': [a['items'][g]['id'] for g in used], 'granule_index': used,
                             'failed': {a['items'][g]['id']: e for g, (_, e) in zip(used, res) if e},
                             'file_sha256': sha(out / f'bands_{aid}.npz')}
        save(out / 'bands.json', rec)
        print(aid, 'granules', len(used), 'failed', len(rec['areas'][aid]['failed']), f'{time.time() - t0:.0f}s',
              flush=True)


def day_series(stack, items, dn, granule, window):
    """Primary-window day composites: (D, 4, H, W) reflectance (NaN invalid), valid mask, day names."""
    names, comp, src = compose_days(stack, items)
    w = np.flatnonzero(in_window(names, window))
    pos = {int(g): k for k, g in enumerate(granule)}
    refl = np.full((len(w), len(BANDS), *stack.shape[1:]), np.nan, np.float32)
    valid = np.zeros((len(w), *stack.shape[1:]), bool)
    for j, d in enumerate(w):
        ok = np.isin(comp[d], VALID)
        for g in np.unique(src[d][ok]):
            sel = ok & (src[d] == g)
            k = pos[int(g)]
            vals = dn[k][:, sel].astype(np.float32)
            good = (vals > 0).all(0)
            base = items[int(g)]['processing_baseline']
            off = -1000.0 if base and float(base) >= 4 else 0.0
            rr, cc = np.nonzero(sel)
            refl[j][:, rr[good], cc[good]] = (vals[:, good] + off) / 10000.0
            valid[j][rr[good], cc[good]] = True
    return [names[d] for d in w], refl, valid


def register(run, bdir):
    from skimage.registration import phase_cross_correlation
    m = load(run / 'manifest.json')
    b = load(bdir / 'bands.json')
    out = {'created_utc': now(), 'source_sha256': sha(__file__), 'bands_sha256': sha(bdir / 'bands.json'),
           'rules': RULES['registration'], 'areas': {}, 'validity_with_bands': {}}
    for aid, a in m['areas'].items():
        if sha(bdir / f'bands_{aid}.npz') != b['areas'][aid]['file_sha256']:
            raise SystemExit(f'Band file changed: {aid}')
        stack = np.load(run / f'scl_{aid}.npz')['scl']
        z = np.load(bdir / f'bands_{aid}.npz')
        names, refl, valid = day_series(stack, a['items'], z['dn'], z['granule'], RULES['windows']['primary'])
        names_j, _, valid_j = day_series(stack, a['items'], z['dn'], z['granule'], RULES['windows']['sensitivity_june'])
        ref_day = next((r['datetime'][:10] for r in a['items'] if r['id'] == a['reference_item']), None)
        cloudy = []
        _, comp, _ = compose_days(stack, a['items'])
        all_names = compose_days(stack, a['items'])[0]
        flags = dict(zip(all_names, partly_cloudy(comp, all_names, ref_day)))
        pc = np.array([flags[n] for n in names], bool)
        out['validity_with_bands'][aid] = {
            'partition': a['partition'],
            'primary': cell_stats(valid.sum(0)), 'primary_partly_cloudy': cell_stats(valid[pc].sum(0)),
            'june': cell_stats(valid_j.sum(0)),
            'best_day': names[int(np.argmax(valid.mean(axis=(1, 2))))],
            'best_day_valid_fraction': float(valid.mean(axis=(1, 2)).max())}
        if a['partition'] != 'train':
            continue
        nir = refl[:, 3]
        rows = []
        for d in range(len(names)):
            vf = float(valid[d].mean())
            if vf < 0.2:
                rows.append({'day': names[d], 'valid_fraction': vf, 'status': 'not estimated'})
                continue
            others = np.delete(nir, d, axis=0)
            with np.errstate(all='ignore'):
                ref = np.nanmedian(others, axis=0)
            rmask = np.isfinite(ref)
            mov = nir[d]
            if vf >= 0.9:
                fill = np.where(valid[d], mov, ref)
                fill = np.where(np.isfinite(fill), fill, np.nanmedian(ref))
                r2 = np.where(rmask, ref, np.nanmedian(ref))
                shift, error, _ = phase_cross_correlation(r2, fill, upsample_factor=10)
                rows.append({'day': names[d], 'valid_fraction': vf, 'status': 'subpixel',
                             'shift_rows': float(shift[0]), 'shift_cols': float(shift[1]), 'error': float(error)})
            else:
                shift = phase_cross_correlation(np.where(rmask, ref, 0), np.where(valid[d], mov, 0),
                                                reference_mask=rmask, moving_mask=valid[d])
                shift = shift[0] if isinstance(shift, tuple) else shift
                rows.append({'day': names[d], 'valid_fraction': vf, 'status': 'masked whole cells',
                             'shift_rows': float(shift[0]), 'shift_cols': float(shift[1])})
        sub = [r for r in rows if r['status'] == 'subpixel']
        mag = [math.hypot(r['shift_rows'], r['shift_cols']) for r in sub]
        msk = [r for r in rows if r['status'] == 'masked whole cells']
        out['areas'][aid] = {
            'days': rows, 'subpixel_days': len(sub),
            'subpixel_shift_cells': {'median': float(np.median(mag)) if mag else None,
                                     'max': float(max(mag)) if mag else None,
                                     'over_0.5': int(sum(v > 0.5 for v in mag))},
            'masked_days': len(msk),
            'masked_nonzero': int(sum(r['shift_rows'] != 0 or r['shift_cols'] != 0 for r in msk))}
        print(aid, out['areas'][aid]['subpixel_days'], out['areas'][aid]['subpixel_shift_cells'],
              'masked', len(msk), 'nonzero', out['areas'][aid]['masked_nonzero'], flush=True)
    save(bdir / 'register.json', out)
    print('saved', bdir / 'register.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('masks').add_argument('--out', type=Path, required=True)
    sub.add_parser('report').add_argument('--run', type=Path, required=True)
    bp = sub.add_parser('bands')
    bp.add_argument('--run', type=Path, required=True)
    bp.add_argument('--out', type=Path, required=True)
    rp = sub.add_parser('register')
    rp.add_argument('--run', type=Path, required=True)
    rp.add_argument('--bands', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'masks':
        masks(args.out)
    elif args.cmd == 'report':
        report(args.run)
    elif args.cmd == 'bands':
        bands(args.run, args.out)
    else:
        register(args.run, args.bands)


if __name__ == '__main__':
    main()
