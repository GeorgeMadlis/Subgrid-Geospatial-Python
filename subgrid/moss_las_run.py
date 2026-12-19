"""MOSS-Lite RoadDetection checkpoint on every existing AOI (runs on the Mac mini, MOSS environment).

Extends the single-patch probe (``moss_probe_acquire`` / ``moss_probe_infer``) to whole AOIs.

acquire  For one AOI, search Planetary Computer ``sentinel-2-l2a`` for 2025 (tile cloud < 40%),
         read SCL for every item on a padded copy of the AOI's 10 m EPSG:3301 grid, and cut the
         padded grid into 60 x 60 px tiles (stride 42 px). For each tile choose 16 dates with the
         probe rule: full SCL coverage, SCL classes 4-7 on >= 90% of the tile, best item per day,
         16 evenly spaced eligible dates. When fewer than 16 dates are eligible, the best remaining
         full-coverage dates by clear fraction fill the set (flagged per tile). Read the ten bands
         (bilinear) of every selected item and subtract 1000 DN for baseline >= 04.00, clamped at 0.
infer    Run the checkpoint per tile (batched), keep the central 42 x 42 px of each tile
         (9 px = 90 m margin), mosaic the 0.6 m probabilities, and aggregate to the AOI 10 m grid
         by maximum and by mean.

Outputs per AOI (``<work>/<aoi>/``): ``s2_stack.npz`` + ``input_manifest.json`` (acquire);
``moss_fine_u8.tif`` (0.6 m, probability x 255), ``moss_p10_max.tif``, ``moss_p10_mean.tif`` and
``inference.json`` (infer). The road probabilities are from a US-trained model and are not
verified geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

BANDS = ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12')
TILE, STRIDE, PAD = 60, 42, 12          # 10 m pixels; STRIDE and PAD are multiples of 3 (fine grid alignment)
MARGIN = (TILE - STRIDE) // 2           # 9 px kept away from each tile edge
FINE = 1000                             # output pixels per tile (0.6 m)
F = FINE / TILE                         # 50/3 fine pixels per 10 m pixel
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
TOKEN = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def post(url, body):
    req = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urlopen(req, timeout=120))


def search(bbox):
    body = {'collections': ['sentinel-2-l2a'], 'bbox': bbox, 'datetime': '2025-01-01/2025-12-31',
            'query': {'eo:cloud_cover': {'lt': 40}}, 'limit': 250}
    feats, url = [], STAC
    while True:
        d = post(url, body)
        feats += d['features']
        nxt = [l for l in d.get('links', []) if l.get('rel') == 'next']
        if not nxt:
            return feats
        url, body = nxt[0]['href'], nxt[0].get('body', body)


class Token:
    def __init__(self):
        self.v, self.t = None, 0.0

    def __call__(self):
        if self.v is None or time.time() - self.t > 1500:
            self.v, self.t = json.load(urlopen(TOKEN, timeout=60))['token'], time.time()
        return self.v


def padded_grid(a):
    """Padded 10 m grid: PAD px before the AOI, enough after it for whole tiles."""
    H, W = a['shape']
    nr = int(np.ceil((PAD + H - MARGIN) / STRIDE))
    nc = int(np.ceil((PAD + W - MARGIN) / STRIDE))
    Hp, Wp = STRIDE * (nr - 1) + TILE, STRIDE * (nc - 1) + TILE
    t = Affine(*a['transform']) * Affine.translation(-PAD, -PAD)
    return t, (Hp, Wp), [(STRIDE * i, STRIDE * j) for i in range(nr) for j in range(nc)]


def acquire(args):
    reg = {a['aoi_id']: a for a in json.loads(Path(args.registry).read_text())['aois']}
    tok = Token()
    for aid in args.aois.split(','):
        a = reg[aid]
        out = Path(args.work) / aid
        if (out / 'input_manifest.json').exists():
            continue
        t0 = time.time()
        grid, (Hp, Wp), tiles = padded_grid(a)
        pb = (grid.c, grid.f + grid.e * Hp, grid.c + grid.a * Wp, grid.f)
        bbox = list(transform_bounds('EPSG:3301', 'EPSG:4326', *pb))
        items = sorted(search(bbox), key=lambda x: x['properties']['datetime'])

        def read(item, band, resampling, dtype):
            href = item['assets'][band]['href']
            if not href.startswith('https://') or '?' in href:
                raise ValueError('Expected unsigned HTTPS asset')
            last = None
            for k in range(4):
                try:
                    with rasterio.open(href + '?' + tok()) as src:
                        dest = np.zeros((Hp, Wp), dtype=dtype)
                        reproject(rasterio.band(src, 1), dest, src_transform=src.transform, src_crs=src.crs,
                                  src_nodata=src.nodata, dst_transform=grid, dst_crs='EPSG:3301', dst_nodata=0,
                                  resampling=resampling)
                        return dest
                except Exception as e:  # noqa: BLE001
                    last = e
                    time.sleep(3 * (k + 1))
            raise last

        failures, scl = [], {}
        with ThreadPoolExecutor(args.jobs) as ex:
            futs = {it['id']: ex.submit(read, it, 'SCL', Resampling.nearest, 'uint8') for it in items}
            for it in items:
                try:
                    scl[it['id']] = futs[it['id']].result()
                except Exception as e:  # noqa: BLE001
                    failures.append({'id': it['id'], 'stage': 'SCL', 'error': f'{type(e).__name__}: {str(e)[:160]}'})
        ok_items = [it for it in items if it['id'] in scl]
        sel_tiles, used = [], set()
        for (r, c) in tiles:
            per_day = {}
            for it in ok_items:
                s = scl[it['id']][r:r + TILE, c:c + TILE]
                if (s == 0).any():
                    continue
                clear = float(np.isin(s, [4, 5, 6, 7]).mean())
                day = it['properties']['datetime'][:10]
                if day not in per_day or clear > per_day[day][1]:
                    per_day[day] = (it['id'], clear)
            days = sorted(per_day)
            elig = [d for d in days if per_day[d][1] >= 0.9]
            if len(elig) >= 16:
                pick = [elig[i] for i in np.linspace(0, len(elig) - 1, 16, dtype=int)]
                rule = 'probe'
            elif len(days) >= 16:
                rest = sorted((d for d in days if d not in elig), key=lambda d: -per_day[d][1])
                pick = sorted(elig + rest[:16 - len(elig)])
                rule = 'filled'
            else:
                sel_tiles.append({'rc': [r, c], 'ids': [], 'rule': 'skipped', 'n_eligible': len(elig)})
                continue
            ids = [per_day[d][0] for d in pick]
            used.update(ids)
            sel_tiles.append({'rc': [r, c], 'ids': ids, 'rule': rule, 'n_eligible': len(elig),
                              'min_clear': round(min(per_day[d][1] for d in pick), 4)})
        used_items = [it for it in ok_items if it['id'] in used]
        dn = np.zeros((len(used_items), len(BANDS), Hp, Wp), 'uint16')
        with ThreadPoolExecutor(args.jobs) as ex:
            futs = {(i, j): ex.submit(read, it, b, Resampling.bilinear, 'uint16')
                    for i, it in enumerate(used_items) for j, b in enumerate(BANDS)}
            for (i, j), f in futs.items():
                v = f.result()
                base = float(used_items[i]['properties']['s2:processing_baseline'])
                dn[i, j] = np.maximum(v.astype('int32') - (1000 if base >= 4 else 0), 0).astype('uint16')
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 's2_stack.npz', dn=dn, ids=np.array([it['id'] for it in used_items]),
                            dates=np.array([it['properties']['datetime'] for it in used_items]), bands=np.array(BANDS))
        doc = {'aoi_id': aid, 'split': a['split'], 'crs': 'EPSG:3301', 'padded_transform': list(grid)[:6],
               'padded_shape': [Hp, Wp], 'aoi_offset_px': [PAD, PAD], 'aoi_shape': a['shape'],
               'tile': TILE, 'stride': STRIDE, 'margin': MARGIN, 'bands': BANDS,
               'search': {'collection': 'sentinel-2-l2a', 'bbox_wgs84': bbox, 'datetime': '2025-01-01/2025-12-31',
                          'eo:cloud_cover_lt': 40, 'n_items': len(items)},
               'selection': 'per tile: full SCL coverage, SCL 4-7 >= 90%, best item per day, 16 evenly spaced; '
                            'if < 16 eligible, fill with best remaining full-coverage days', 'scl_7_uncertain': True,
               'radiometry': 'raw L2A DN; subtract 1000 for baseline >= 04.00, clamp to zero',
               'failures': failures, 'tiles': sel_tiles, 'retrieved_utc': now(),
               'items': [{'id': it['id'], 'datetime': it['properties']['datetime'],
                          'baseline': it['properties']['s2:processing_baseline'],
                          'assets': {b: it['assets'][b]['href'] for b in (*BANDS, 'SCL')}} for it in used_items],
               'sha256': sha(out / 's2_stack.npz'), 'seconds': round(time.time() - t0, 1),
               'licence': 'Copernicus Sentinel data 2025'}
        (out / 'input_manifest.json').write_text(json.dumps(doc, indent=1) + '\n')
        rules = [t['rule'] for t in sel_tiles]
        print(aid, 'items', len(items), 'used', len(used_items), 'tiles', len(tiles),
              {k: rules.count(k) for k in set(rules)}, f'{time.time() - t0:.0f}s', flush=True)


def _starts(n_cells):
    """First fine index of each 10 m cell (fine pixel j belongs to cell floor(j / F))."""
    return np.ceil(np.arange(n_cells) * F - 1e-9).astype(int)


def infer(args):
    import torch
    from super_resolved_prediction.datamodules.geosr import GEOSR_S2_MEAN, GEOSR_S2_STD
    from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule

    model = MOSSLiteLitModule.load_from_checkpoint(args.checkpoint, map_location='cpu', weights_only=False,
                                                   strict=True, compile=False, fid_metric=False)
    model.eval().to(args.device)
    ck_sha = sha(args.checkpoint)
    mean = np.asarray(GEOSR_S2_MEAN['road_detection'], 'float32')[None, :, None, None]
    std = np.asarray(GEOSR_S2_STD['road_detection'], 'float32')[None, :, None, None]
    for aid in args.aois.split(','):
        out = Path(args.work) / aid
        man_p = out / 'input_manifest.json'
        while not man_p.exists():                     # acquisition runs alongside
            time.sleep(20)
        if (out / 'inference.json').exists():
            continue
        meta = json.loads(man_p.read_text())
        if sha(out / 's2_stack.npz') != meta['sha256']:
            raise ValueError(f'{aid}: input checksum mismatch')
        z = np.load(out / 's2_stack.npz')
        dn, ids = z['dn'], list(z['ids'])
        doy = [datetime.fromisoformat(str(d).replace('Z', '+00:00')).timetuple().tm_yday for d in z['dates']]
        Hp, Wp = meta['padded_shape']
        # uint8 mosaic (probability x 254; 255 = not covered) keeps memory low on large AOIs.
        fine = np.full((int(round(Hp * F)), int(round(Wp * F))), 255, 'uint8')
        t0, n_tiles, gpu = time.time(), 0, 0.0
        jobs = [t for t in meta['tiles'] if t['ids']]
        m0, m1 = int(round(MARGIN * F)), int(round((TILE - MARGIN) * F))
        for k in range(0, len(jobs), args.batch):
            chunk = jobs[k:k + args.batch]
            xs, ts = [], []
            for t in chunk:
                r, c = t['rc']
                idx = [ids.index(i) for i in t['ids']]
                idx = [idx[o] for o in np.argsort([doy[i] for i in idx], kind='stable')]
                frames = dn[idx, :, r:r + TILE, c:c + TILE].astype('float32')
                xs.append((frames - mean) / std)
                ts.append([doy[i] for i in idx])
            x = torch.from_numpy(np.stack(xs)).to(args.device)
            tt = torch.tensor(ts, dtype=torch.float32, device=args.device)
            g0 = time.perf_counter()
            with torch.inference_mode():
                probs = torch.sigmoid(model(x, target_size=(FINE, FINE), temporal_embedding=tt)).float().cpu().numpy()
            gpu += time.perf_counter() - g0
            probs = probs.reshape(len(chunk), FINE, FINE)
            for t, p in zip(chunk, probs):
                r, c = t['rc']
                fr, fc = int(round(r * F)), int(round(c * F))
                # Tiles at the padded border keep their outer margin (no neighbour covers it).
                a0r = 0 if r == 0 else m0
                a0c = 0 if c == 0 else m0
                a1r = FINE if r + TILE >= Hp else m1
                a1c = FINE if c + TILE >= Wp else m1
                fine[fr + a0r:fr + a1r, fc + a0c:fc + a1c] = np.round(p[a0r:a1r, a0c:a1c] * 254).astype('uint8')
            n_tiles += len(chunk)
        del dn
        # Crop to the AOI and aggregate to its 10 m grid, in strips of 10 m rows.
        H, W = meta['aoi_shape']
        o = int(round(PAD * F))
        hf, wf = int(np.ceil(H * F)), int(np.ceil(W * F))
        u8 = fine[o:o + hf, o:o + wf]
        sr, sc = _starts(H), _starts(W)
        p_max = np.full((H, W), np.nan, 'float32')
        p_mean = np.full((H, W), np.nan, 'float32')
        for k0 in range(0, H, 60):
            k1 = min(k0 + 60, H)
            f0, f1 = sr[k0], (sr[k1] if k1 < H else hf)
            blk = u8[f0:f1].astype('float32')
            va = blk < 255
            blk[~va] = 0.0
            rs = sr[k0:k1] - f0
            mx = np.maximum.reduceat(np.maximum.reduceat(np.where(va, blk, -1.0), rs, axis=0), sc, axis=1) / 254
            sm = np.add.reduceat(np.add.reduceat(blk, rs, axis=0), sc, axis=1) / 254
            n = np.add.reduceat(np.add.reduceat(va.astype('float32'), rs, axis=0), sc, axis=1)
            p_max[k0:k1] = np.where(n > 0, mx, np.nan)
            p_mean[k0:k1] = np.where(n > 0, sm / np.maximum(n, 1), np.nan)
        t10 = Affine(*meta['padded_transform']) * Affine.translation(PAD, PAD)
        prof = dict(driver='GTiff', crs='EPSG:3301', compress='deflate', tiled=True, blockxsize=256, blockysize=256)
        for name, arr in (('moss_p10_max', p_max), ('moss_p10_mean', p_mean)):
            with rasterio.open(out / f'{name}.tif', 'w', height=H, width=W, count=1, dtype='float32',
                               transform=t10, nodata=np.nan, **prof) as dst:
                dst.write(arr, 1)
                dst.set_band_description(1, f'MOSS-Lite road probability, {name.split("_")[-1]} over 10 m cell (unvalidated)')
        with rasterio.open(out / 'moss_fine_u8.tif', 'w', height=hf, width=wf, count=1, dtype='uint8',
                           transform=t10 * Affine.scale(1 / F, 1 / F), nodata=255, **prof) as dst:
            dst.write(np.ascontiguousarray(u8), 1)
            dst.set_band_description(1, 'MOSS-Lite road probability x 254 at 0.6 m (255 = no data; unvalidated)')
        del fine, u8
        summary = {'aoi_id': aid, 'device': args.device, 'torch': torch.__version__, 'batch': args.batch,
                   'tiles': n_tiles, 'tiles_skipped': len(meta['tiles']) - len(jobs),
                   'forward_seconds': round(gpu, 1), 'total_seconds': round(time.time() - t0, 1),
                   'checkpoint_sha256': ck_sha, 'input_sha256': meta['sha256'],
                   'outputs': {f: sha(out / f) for f in ('moss_p10_max.tif', 'moss_p10_mean.tif', 'moss_fine_u8.tif')},
                   'fraction_10m_max_ge_0_5': float(np.nanmean(p_max >= 0.5)),
                   'interpretation': 'US-trained road probability; not verified geometry.', 'utc': now()}
        (out / 'inference.json').write_text(json.dumps(summary, indent=1) + '\n')
        print(aid, n_tiles, 'tiles', f'forward {gpu:.0f}s total {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('acquire', 'infer'):
        p = sub.add_parser(name)
        p.add_argument('--registry', required=True)
        p.add_argument('--work', required=True)
        p.add_argument('--aois', required=True, help='comma-separated AOI ids, processed in order')
    sub.choices['acquire'].add_argument('--jobs', type=int, default=8)
    sub.choices['infer'].add_argument('--checkpoint', required=True)
    sub.choices['infer'].add_argument('--device', choices=('mps', 'cpu'), default='mps')
    sub.choices['infer'].add_argument('--batch', type=int, default=1)
    a = ap.parse_args()
    {'acquire': acquire, 'infer': infer}[a.cmd](a)


if __name__ == '__main__':
    main()
