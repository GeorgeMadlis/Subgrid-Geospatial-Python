"""Blinded orthophoto audit kit for detected linear structures (human labelling required).

Samples detected segments from a chosen output on the development AOIs:
  * "unmatched" segments (Stage B truth 'none': no mapped reference within tolerance along most of it),
    drawn with probability proportional to length;
  * "matched" control segments (a mapped positive class), so that the auditor's agreement with the maps
    can be measured on the same sheet.
The two groups are shuffled together. Each chip shows the Maa- ja Ruumiamet orthophoto (WMS layer
EESTIFOTO) around the segment with the detected line drawn in red; mapped references are NOT drawn.
The key (which group each chip belongs to, and its map class) is written to a separate file that the
auditor should not open before labelling.

  python -m subgrid.linear_v5_audit build --n-unmatched 60 --n-matched 20
  python -m subgrid.linear_v5_audit score      # after audit_form.csv has been filled in
"""
from __future__ import annotations

import argparse
import csv
import io
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import requests
import shapely
from PIL import Image

from subgrid.corridor_data import UA, commit, load, now, save
from subgrid.linear_v4 import extract_lines, load_items, segment_truth
from subgrid.linear_v5 import DEV_COHORT, OUT, V4, extract_nms

WMS = 'https://kaart.maaamet.ee/wms/fotokaart'
LAYER = 'EESTIFOTO'
CHIP_M = 400.0
CHIP_PX = 800
AUDIT = OUT / 'audit'
CATEGORIES = ['road_or_track', 'power_line_corridor', 'cutline_or_ride', 'ditch_or_canal', 'railway', 'pipeline',
              'field_boundary_one_sided', 'forest_edge_one_sided', 'tree_line_or_hedgerow', 'clearcut_or_open_patch',
              'no_visible_structure', 'other', 'cannot_tell']


def get_ortho(bounds):
    x0, y0, x1, y1 = bounds
    params = {'service': 'WMS', 'version': '1.1.1', 'request': 'GetMap', 'layers': LAYER, 'styles': '',
              'srs': 'EPSG:3301', 'bbox': f'{x0},{y0},{x1},{y1}', 'width': CHIP_PX, 'height': CHIP_PX,
              'format': 'image/jpeg'}
    for i in range(4):
        try:
            r = requests.get(WMS, params=params, timeout=120, headers=UA)
            r.raise_for_status()
            if not r.headers.get('content-type', '').startswith('image'):
                raise ValueError(r.text[:200])
            return Image.open(io.BytesIO(r.content)).convert('RGB'), r.url
        except Exception:  # noqa: BLE001
            if i == 3:
                raise
            time.sleep(5 * 2 ** i)


def build(args):
    rng = np.random.default_rng(args.seed)
    items = load_items(DEV_COHORT)
    z = np.load(V4 / 'oof' / f'{args.source}.npz')
    pool = []
    for it in items:
        p = z[it['aid']]
        fn = extract_nms if args.nms else extract_lines
        for s in fn(p, it['valid'], it['transform'], eps_log10=0.0):
            if s['geom'].length < 100:
                continue
            y, purity = segment_truth(s, it)
            pool.append({'aid': it['aid'], 'geom': s['geom'], 'truth': y, 'purity': purity, 'length_m': s['geom'].length})
    un = [q for q in pool if q['truth'] == 'none']
    ma = [q for q in pool if q['truth'] not in ('none', 'other_line')]
    w = np.array([q['length_m'] for q in un])
    pick_u = rng.choice(len(un), min(args.n_unmatched, len(un)), replace=False, p=w / w.sum())
    pick_m = rng.choice(len(ma), min(args.n_matched, len(ma)), replace=False)
    chosen = [dict(un[i], group='unmatched') for i in pick_u] + [dict(ma[i], group='matched') for i in pick_m]
    rng.shuffle(chosen)
    (AUDIT / 'chips').mkdir(parents=True, exist_ok=True)
    key, rows = [], []
    for k, q in enumerate(chosen, 1):
        cid = f'chip_{k:03d}'
        mid = q['geom'].interpolate(0.5, normalized=True)
        b = (mid.x - CHIP_M / 2, mid.y - CHIP_M / 2, mid.x + CHIP_M / 2, mid.y + CHIP_M / 2)
        img, url = get_ortho(b)
        fig, ax = plt.subplots(figsize=(6, 6), dpi=CHIP_PX // 6)
        ax.imshow(img, extent=(b[0], b[2], b[1], b[3]))
        g = q['geom'].intersection(shapely.box(*b))
        for ln in ([g] if g.geom_type == 'LineString' else getattr(g, 'geoms', [])):
            if ln.geom_type == 'LineString':
                x, y = ln.xy
                ax.plot(x, y, color='red', lw=1.2, alpha=0.8)
        ax.set_xlim(b[0], b[2])
        ax.set_ylim(b[1], b[3])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{cid} (400 m across)', fontsize=9)
        fig.savefig(AUDIT / 'chips' / f'{cid}.png', bbox_inches='tight')
        plt.close(fig)
        rows.append({'chip_id': cid, 'file': f'chips/{cid}.png', 'category': '', 'confidence_1to3': '', 'notes': ''})
        key.append({'chip_id': cid, 'group': q['group'], 'map_class': q['truth'], 'purity': q['purity'],
                    'aoi': q['aid'], 'length_m': round(q['length_m'], 1), 'centre_epsg3301': [round(mid.x, 1), round(mid.y, 1)],
                    'chip_bounds_epsg3301': [round(v, 1) for v in b], 'wms_url': url})
        time.sleep(0.5)
    with open(AUDIT / 'audit_form.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    save(AUDIT / 'audit_key_DO_NOT_OPEN_BEFORE_LABELLING.json', {
        'created_utc': now(), 'python_source_commit': commit(), 'source': args.source, 'nms': args.nms,
        'eps_log10': 0.0, 'pool_segments': len(pool), 'pool_unmatched_km': round(sum(q['length_m'] for q in un) / 1000, 1),
        'pool_matched_km': round(sum(q['length_m'] for q in ma) / 1000, 1), 'seed': args.seed, 'chips': key})
    (AUDIT / 'README.md').write_text(
        '# Blinded orthophoto audit\n\n'
        f'Each chip in `chips/` is a {CHIP_M:.0f} m square of the Maa- ja Ruumiamet orthophoto (WMS layer {LAYER}) '
        'centred on a detected line (red).\n'
        'For each chip, fill in `audit_form.csv`:\n\n'
        '- `category`: the main thing under the red line, one of: ' + ', '.join(f'`{c}`' for c in CATEGORIES) + '.\n'
        '- `confidence_1to3`: 1 = unsure, 3 = certain.\n- `notes`: optional.\n\n'
        'Do not open `audit_key_DO_NOT_OPEN_BEFORE_LABELLING.json` until every row is filled in. Then run\n'
        '`python -m subgrid.linear_v5_audit score`.\n\n'
        'The orthophoto mosaic date varies by region and may differ from the 2025 Sentinel-2 scene.\n'
        'Orthophoto: Maa- ja Ruumiamet (Estonian Land and Spatial Development Board).\n')
    print(f'{len(rows)} chips written to {AUDIT}')


def score(args):
    key = {k['chip_id']: k for k in load(AUDIT / 'audit_key_DO_NOT_OPEN_BEFORE_LABELLING.json')['chips']}
    rows = list(csv.DictReader(open(AUDIT / 'audit_form.csv')))
    if any(not r['category'] for r in rows):
        raise SystemExit('audit_form.csv has empty categories')
    real = {'road_or_track', 'power_line_corridor', 'cutline_or_ride', 'ditch_or_canal', 'railway', 'pipeline'}
    out = {}
    for grp in ('unmatched', 'matched'):
        sel = [r for r in rows if key[r['chip_id']]['group'] == grp]
        wts = np.array([key[r['chip_id']]['length_m'] for r in sel])
        cats = [r['category'] for r in sel]
        out[grp] = {'n': len(sel), 'counts': {c: cats.count(c) for c in sorted(set(cats))},
                    'real_linear_structure_frac': float(np.mean([c in real for c in cats])) if cats else None,
                    'real_linear_structure_frac_length_weighted': float(np.sum(wts * np.array([c in real for c in cats])) / wts.sum()) if cats else None}
    save(AUDIT / 'audit_scores.json', out | {'scored_utc': now()})
    print(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('build')
    p.add_argument('--source', default='UNET_L')
    p.add_argument('--nms', action='store_true', default=True)
    p.add_argument('--n-unmatched', type=int, default=60)
    p.add_argument('--n-matched', type=int, default=20)
    p.add_argument('--seed', type=int, default=20261211)
    sub.add_parser('score')
    a = ap.parse_args()
    {'build': build, 'score': score}[a.cmd](a)


if __name__ == '__main__':
    main()
