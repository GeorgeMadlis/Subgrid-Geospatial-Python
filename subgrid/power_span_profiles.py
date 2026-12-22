"""Cross-sections through mapped power spans on the spent v5 areas (descriptive diagnosis only).

For every span in the Codex span trace (runs/power-corridor-20261221/paths/span_trace.csv), sample the
three Stage B input maps (LAS U-Net, power U-Net, P_v4), Sentinel-2 NDVI and WorldCover tree cover on a
grid of across-track offsets every 10 m along the span. Summarise whether a forest clearing is visible,
its apparent width, how strongly each map responds within the 40 m tolerance and where the LAS ridge
sits relative to the mapped axis. Nothing here changes any detector, threshold or score.

    python -m subgrid.power_span_profiles --trace runs/power-corridor-20261221/paths/span_trace.csv \
        --out runs/power-hv-20261221/diagnosis
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from subgrid import linear_v4 as v4, linear_v5 as v5, moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.power_metrics import maps_for
from subgrid.power_spans import runs

OFFS = np.arange(-150.0, 151.0, 10.0)
NEAR = np.abs(OFFS) <= 40.0          # the v5 power_hv tolerance
CENTRE = np.abs(OFFS) <= 10.0
FLANK = (np.abs(OFFS) >= 60.0) & (np.abs(OFFS) <= 150.0)
STEP = 10.0


def context(flank_tree):
    if flank_tree >= 0.5:
        return 'forest'
    if flank_tree < 0.2:
        return 'open'
    return 'mixed'


def clearing_width(ndvi_row):
    """Contiguous width around the axis where NDVI stays below halfway between centre and flanks."""
    c = np.nanmean(ndvi_row[CENTRE])
    f = np.nanmean(ndvi_row[FLANK])
    if not (np.isfinite(c) and np.isfinite(f)) or f - c < 0.05:
        return np.nan
    low = ndvi_row < (c + f) / 2
    i0 = int(np.argmin(np.abs(OFFS)))
    if not low[i0]:
        return np.nan
    lo = hi = i0
    while lo > 0 and low[lo - 1]:
        lo -= 1
    while hi < len(OFFS) - 1 and low[hi + 1]:
        hi += 1
    if lo == 0 or hi == len(OFFS) - 1:
        return np.nan                     # no forest edge inside +-150 m
    return float(OFFS[hi] - OFFS[lo] + STEP)


def span_summary(it, rasters, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    u = (b - a) / L
    n = np.array([-u[1], u[0]])
    t = np.arange(STEP / 2, L, STEP)
    grid = a[None, None, :] + t[:, None, None] * u[None, None, :] + OFFS[None, :, None] * n[None, None, :]
    flat = grid.reshape(-1, 2)
    S = {k: v4.sample_raster(r, flat, it['transform']).reshape(len(t), len(OFFS)) for k, r in rasters.items()}
    out = {'length_m': round(L, 1), 'n_along': len(t)}
    for k in ('LAS', 'POW', 'PV4'):
        near = np.nanmax(np.where(NEAR[None, :], S[k], np.nan), axis=1)
        out[f'{k}_near_median'] = float(np.nanmedian(near))
        out[f'{k}_near_frac06'] = float(np.nanmean(near >= 0.6))
        out[f'{k}_near_frac04'] = float(np.nanmean(near >= 0.4))
    # LAS ridge: offset of the across-track maximum (within +-150 m) where that maximum is >= 0.4
    best = np.nanargmax(np.nan_to_num(S['LAS'], nan=-1), axis=1)
    strong = np.nanmax(S['LAS'], axis=1) >= 0.4
    off = np.abs(OFFS[best])[strong]
    out['LAS_peak_abs_offset_median'] = float(np.median(off)) if off.size else np.nan
    out['LAS_peak_share_beyond40'] = float(np.mean(off > 40)) if off.size else np.nan
    out['flank_tree'] = float(np.nanmean(S['tree'][:, FLANK]))
    out['centre_tree'] = float(np.nanmean(S['tree'][:, CENTRE]))
    out['flank_crop'] = float(np.nanmean(S['crop'][:, FLANK]))
    for k in ('ndvi', 'myndvi'):
        out[f'{k}_contrast'] = float(np.nanmedian(np.nanmean(S[k][:, FLANK], 1) - np.nanmean(S[k][:, CENTRE], 1)))
    widths = np.array([clearing_width(row) for row in S['myndvi']])
    out['clearing_width_median'] = float(np.nanmedian(widths)) if np.isfinite(widths).any() else np.nan
    out['clearing_width_share'] = float(np.mean(np.isfinite(widths)))
    out['context'] = context(out['flank_tree'])
    return out, S


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trace', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with a.trace.open() as f:
        trace = [r for r in csv.DictReader(f)]
    groups = [g for g in runs(load(las.OUT / 'aois.json')['aois']) if g[0]['split'] == 'test_v5']
    items = {it['aid']: it for it in v5.load_test_items()}
    rows, along = [], {}
    for aid in v5.TEST_IDS:
        it = items[aid]
        las_p, pv4, pow_ = maps_for(aid, False)
        rasters = {'LAS': las_p, 'POW': pow_, 'PV4': pv4, 'ndvi': it['layers']['NDVI'],
                   'myndvi': it['layers']['myNDVI_med'], 'tree': it['layers']['wc_tree'],
                   'crop': it['layers']['wc_crop']}
        area_trace = [r for r in trace if r['aoi'] == aid]
        spans = [(g[1][j], g[2][j], g[2][j + 1]) for g in groups if g[0]['aoi_id'] == aid
                 for j in range(len(g[1]))]
        if len(spans) != len(area_trace):
            raise ValueError(f'{aid}: {len(spans)} spans against {len(area_trace)} trace rows')
        for (sp, p0, p1), r in zip(spans, area_trace):
            if (str(sp['nodes'][0]), str(sp['nodes'][1])) != (r['node_a'], r['node_b']):
                raise ValueError(f'{aid}: span order differs from the trace')
            summ, S = span_summary(it, rasters, p0, p1)
            rows.append({k: r[k] for k in ('aoi', 'group', 'way', 'kv', 'node_a', 'node_b', 'metres',
                                           'outcome', 'union', 'cover', 'road_cross')} | summ)
            if aid == 'test_v5_03':
                along[f"{r['way']}_{r['node_a']}_{r['node_b']}"] = {k: S[k] for k in ('LAS', 'POW', 'PV4', 'myndvi', 'tree')}
    fields = list(rows[0])
    with (a.out / 'span_profiles.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(a.out / 'test_v5_03_cross_sections.npz', offsets=OFFS,
                        **{f'{k}__{v}': arr for k, d in along.items() for v, arr in d.items()})

    def summarise(sel):
        res = {'n': len(sel), 'outcome': dict(Counter(r['outcome'] for r in sel)),
               'context': dict(Counter(r['context'] for r in sel))}
        for k in ('LAS_near_median', 'POW_near_median', 'PV4_near_median', 'LAS_near_frac06', 'PV4_near_frac06',
                  'LAS_peak_abs_offset_median', 'LAS_peak_share_beyond40', 'flank_tree', 'myndvi_contrast',
                  'clearing_width_median', 'clearing_width_share'):
            v = np.array([r[k] for r in sel], float)
            res[k] = round(float(np.nanmedian(v)), 3) if np.isfinite(v).any() else None
        return res
    summary = defaultdict(dict)
    for aid in (*v5.TEST_IDS, 'pooled'):
        for grp in ('long', 'mv_long', 'mv_short'):
            sel = [r for r in rows if r['group'] == grp and (aid == 'pooled' or r['aoi'] == aid)]
            if not sel:
                continue
            summary[aid][grp] = summarise(sel)
            for ctx in ('forest', 'mixed', 'open'):
                s2 = [r for r in sel if r['context'] == ctx]
                if s2:
                    summary[aid][f'{grp}_{ctx}'] = summarise(s2)
            for oc in ('extraction', 'strict_nfa', 'disconnected', 'ranking', 'selected'):
                s2 = [r for r in sel if r['outcome'] == oc]
                if s2:
                    summary[aid][f'{grp}_outcome_{oc}'] = summarise(s2)
    for r in rows:
        r['_route'] = f"{r['aoi']}:{r['way']}"
    for route in sorted({r['_route'] for r in rows if r['group'] == 'long'}):
        summary['routes'][route] = summarise([r for r in rows if r['_route'] == route])
    save(a.out / 'span_profiles.json', {'created_utc': now(), 'python_source_commit': commit(),
                                        'source_sha256': sha(__file__), 'trace': str(a.trace),
                                        'trace_sha256': sha(a.trace), 'summary': summary,
                                        'definitions': {'near': '|offset| <= 40 m', 'centre': '|offset| <= 10 m',
                                                        'flank': '60-150 m either side',
                                                        'context': 'forest: flank WorldCover tree >= 0.5; open: < 0.2',
                                                        'clearing_width': 'contiguous myNDVI_med below halfway '
                                                                          'between centre and flank, both edges '
                                                                          'inside +-150 m'}})
    for aid in ('test_v5_03', 'pooled'):
        for k, v in summary[aid].items():
            print(aid, k, v)
    for k, v in summary['routes'].items():
        print(k, v)


if __name__ == '__main__':
    main()
