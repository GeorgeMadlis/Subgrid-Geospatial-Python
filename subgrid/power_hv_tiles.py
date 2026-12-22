"""Tile bootstrap for the power v6 fresh test (rules section 4, declared as a secondary interval).

The test command (power_hv test) did not compute it; this script computes it afterwards from the saved segment
geometry, with the v5 tile size (200 x 200 pixels = 2 x 2 km) and the same scorer and bootstrap as the test.

    python -m subgrid.power_hv_tiles --test runs/power-hv-20261221/test
    python -m subgrid.power_hv_tiles --set v7 --test runs/power-hv-20261222/test   # v7 rules section 3 (secondary)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import shape

from subgrid import linear_v4 as v4
from subgrid.corridor_data import load, now, save, sha
from subgrid.power_hv import RES, counts, metrics, paired_bootstrap
from subgrid.power_hv_test import fresh_items

TILE_PX = 200
KEYS = ('hit_hv', 'n_hv', 'det_hv', 'n_det')


def tile_counts(it, segs, refs):
    """Per-tile hit_hv, n_hv, det_hv, n_det with the scorer of power_hv.counts."""
    out = defaultdict(lambda: dict.fromkeys(KEYS, 0))
    key = lambda r, c: f"{it['aid']}:{r // TILE_PX}:{c // TILE_PX}"
    grid = v4.rasterise_lines(segs, it) if segs else np.zeros(it['shape'], bool)
    d = ndimage.distance_transform_edt(~grid) * RES if grid.any() else np.full(it['shape'], np.inf)
    rc = np.asarray(refs[1], int).reshape(-1, 2)
    hit = d[rc[:, 0], rc[:, 1]] <= v4.TOL[1]
    for (r, c), h in zip(rc, hit):
        t = out[key(r, c)]
        t['n_hv'] += 1
        t['hit_hv'] += int(h)
    xy = [shapely.get_coordinates(shapely.line_interpolate_point(g, np.arange(RES / 2, g.length, RES)))
          for g in segs if g.length >= RES]
    if xy:
        xy = np.vstack(xy)
        lab, inside = v4.sample_class(it, xy)
        rows, cols, _ = v4.xy_to_rc(xy, it['transform'], it['shape'])
        for r, c, lb in zip(rows[inside], cols[inside], lab[inside]):
            t = out[key(r, c)]
            t['n_det'] += 1
            t['det_hv'] += int(lb == 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--set', default='v6', choices=('v6', 'v7'))
    a = ap.parse_args()
    if a.set == 'v7':
        return main_v7(a)
    res = load(a.test / 'results.json')
    tiles = {k: {} for k in ('v6', 'v5', 'P_v4_nfa')}
    check = {}
    for it in fresh_items():
        fc = load(a.test / 'segments' / f"{it['aid']}_epsg3301.geojson")
        refs = v4.ref_samples(it)
        for k in tiles:
            segs = [shape(f['geometry']) for f in fc['features'] if f['properties']['output'] == k]
            tc = tile_counts(it, segs, refs)
            tiles[k].update(tc)
            # the tile sums must equal the area counts in results.json
            tot = {q: sum(t[q] for t in tc.values()) for q in KEYS}
            ref = {q: counts(it, [{'geom': g} for g in segs], refs)[q] for q in KEYS}
            check[f"{k}:{it['aid']}"] = tot == ref
        print(it['aid'], 'tiles done', flush=True)
    if not all(check.values()):
        raise ValueError(f'Tile sums differ from area counts: {[k for k, v in check.items() if not v]}')
    names = sorted(set().union(*[t.keys() for t in tiles.values()]))
    rows = {k: [tiles[k].get(n, dict.fromkeys(KEYS, 0)) for n in names] for k in tiles}
    out = {'created_utc': now(), 'note': 'computed after the test run; declared in rules section 4 as secondary',
           'tile_px': TILE_PX, 'n_tiles': len(names), 'tile_sums_match_area_counts': True,
           'results_sha256': sha(a.test / 'results.json'), 'source_sha256': sha(__file__),
           'pooled_F_hv_check': {k: metrics(rows[k])['F_hv'] for k in rows},
           'pooled_F_hv_results': {k: res['pooled'][k]['F_hv'] for k in rows},
           'tile_bootstrap_v6_minus_v5': paired_bootstrap(rows['v6'], rows['v5']),
           'tile_bootstrap_v6_minus_P_v4': paired_bootstrap(rows['v6'], rows['P_v4_nfa'])}
    save(a.test / 'tile_bootstrap.json', out)
    print({k: out[k] for k in ('n_tiles', 'pooled_F_hv_check', 'pooled_F_hv_results')})
    print('v6-v5', out['tile_bootstrap_v6_minus_v5']['dF_95'], 'v6-P_v4', out['tile_bootstrap_v6_minus_P_v4']['dF_95'])


def collect(test, items, outputs):
    tiles = {k: {} for k in outputs}
    check = {}
    for it in items:
        fc = load(test / 'segments' / f"{it['aid']}_epsg3301.geojson")
        refs = v4.ref_samples(it)
        for k in tiles:
            segs = [shape(f['geometry']) for f in fc['features'] if f['properties']['output'] == k]
            tc = tile_counts(it, segs, refs)
            tiles[k].update(tc)
            tot = {q: sum(t[q] for t in tc.values()) for q in KEYS}
            ref = {q: counts(it, [{'geom': g} for g in segs], refs)[q] for q in KEYS}
            check[f"{k}:{it['aid']}"] = tot == ref
        print(it['aid'], 'tiles done', flush=True)
    if not all(check.values()):
        raise ValueError(f'Tile sums differ from area counts: {[k for k, v in check.items() if not v]}')
    names = sorted(set().union(*[t.keys() for t in tiles.values()]))
    return names, {k: [tiles[k].get(n, dict.fromkeys(KEYS, 0)) for n in names] for k in tiles}


def main_v7(a):
    from subgrid.power_hv_floor import V7_FRESH, paired_bootstrap_ckf
    res = load(a.test / 'results.json')
    outputs = list(res['pooled'])
    names, rows = collect(a.test, fresh_items(V7_FRESH), outputs)
    out = {'created_utc': now(), 'note': 'v7 rules section 3: secondary tile bootstrap, from the saved segments',
           'tile_px': TILE_PX, 'n_tiles': len(names), 'tile_sums_match_area_counts': True,
           'results_sha256': sha(a.test / 'results.json'), 'source_sha256': sha(__file__),
           'pooled_check': {k: [metrics(rows[k])[q] for q in ('C_hv', 'K_hv')] for k in rows},
           'pooled_results': {k: [res['pooled'][k][q] for q in ('C_hv', 'K_hv')] for k in rows},
           **{f'tile_bootstrap_v7_minus_{b}': paired_bootstrap_ckf(rows['v7'], rows[b]) for b in outputs if b != 'v7'}}
    save(a.test / 'tile_bootstrap.json', out)
    b = out['tile_bootstrap_v7_minus_v5']
    print('tiles', len(names), 'v7-v5 dK', b['dK_95'], 'dC', b['dC_95'], 'dF', b['dF_95'])


if __name__ == '__main__':
    main()
