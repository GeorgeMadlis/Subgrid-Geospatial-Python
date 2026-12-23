"""Acquire one bounded development patch for the MOSS RoadDetection probe.

Run with a saved Planetary Computer STAC search and an existing AOI manifest.
Only unsigned provider URLs are recorded. Outputs remain under an ignored run directory.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject

BANDS = ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogue', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads(args.catalogue.read_text())
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('split') != 'dev' or manifest.get('aoi_id') != 'dev_11':
        raise ValueError('This bounded probe accepts only the inspected dev_11 manifest')
    transform = Affine(*manifest['grid']['transform'])
    col = (manifest['grid']['width'] - 60) // 2
    row = (manifest['grid']['height'] - 60) // 2
    grid = transform * Affine.translation(col, row)
    token_url = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a'
    token = json.load(urlopen(token_url, timeout=30))['token']

    def read(item, band, resampling, dtype):
        href = item['assets'][band]['href']
        if not href.startswith('https://') or '?' in href:
            raise ValueError('Expected unsigned HTTPS asset')
        with rasterio.open(href + '?' + token) as src:
            dest = np.zeros((60, 60), dtype=dtype)
            reproject(rasterio.band(src, 1), dest, src_transform=src.transform,
                      src_crs=src.crs, src_nodata=src.nodata, dst_transform=grid,
                      dst_crs='EPSG:3301', dst_nodata=0, resampling=resampling)
            return dest

    candidates = sorted(catalog['features'], key=lambda x: x['properties']['datetime'])
    screened, failures = [], []
    for item in candidates:
        try:
            scl = read(item, 'SCL', Resampling.nearest, 'uint8')
            clear = float(np.isin(scl, [4, 5, 6, 7]).mean())
            screened.append((item, clear))
            print(item['id'], 'clear', round(clear, 4), flush=True)
        except Exception as exc:
            failures.append({'id': item['id'], 'error': type(exc).__name__})
            print(item['id'], 'failed', type(exc).__name__, flush=True)
    eligible = [(item, clear) for item, clear in screened if clear >= 0.9]
    # One observation per date: choose the scene with highest patch clear fraction.
    unique = {}
    for item, clear in eligible:
        date = item['properties']['datetime'][:10]
        if date not in unique or clear > unique[date][1]:
            unique[date] = (item, clear)
    eligible = [unique[date] for date in sorted(unique)]
    if len(eligible) < 16:
        raise RuntimeError(f'Only {len(eligible)} unique clear dates; 16 required')
    indexes = np.linspace(0, len(eligible) - 1, 16, dtype=int)
    selected = [eligible[i] for i in indexes]
    frames, items = [], []
    for item, clear in selected:
        baseline = float(item['properties']['s2:processing_baseline'])
        frame = np.stack([read(item, b, Resampling.bilinear, 'uint16') for b in BANDS])
        if np.any(frame == 0):
            raise RuntimeError(f'No-data values in selected frame {item["id"]}')
        frame = np.maximum(frame.astype('int32') - (1000 if baseline >= 4 else 0), 0).astype('uint16')
        frames.append(frame)
        items.append({'id': item['id'], 'datetime': item['properties']['datetime'],
                      'baseline': baseline, 'patch_clear_fraction': clear,
                      'assets': {b: item['assets'][b]['href'] for b in (*BANDS, 'SCL')}})
        print('acquired', item['id'], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 's2_patch.npz', dn=np.stack(frames),
                        dates=np.array([v['datetime'] for v in items]), bands=np.array(BANDS))
    digest = hashlib.sha256((args.out / 's2_patch.npz').read_bytes()).hexdigest()
    doc = {'aoi_id': 'dev_11', 'split': 'dev', 'patch_row_col': [row, col],
           'shape': [60, 60], 'crs': 'EPSG:3301', 'transform': list(grid)[:6],
           'bands': BANDS, 'selection': 'SCL 4-7 >= 90%, best per day, 16 evenly spaced eligible dates',
           'scl_7_uncertain': True, 'screened': len(screened), 'failures': failures,
           'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'items': items,
           'radiometry': 'raw L2A DN; subtract 1000 for baseline >= 04.00, clamp to zero',
           'sha256': digest, 'licence': 'Copernicus Sentinel data 2025'}
    (args.out / 'input_manifest.json').write_text(json.dumps(doc, indent=2) + '\n')


if __name__ == '__main__':
    main()
