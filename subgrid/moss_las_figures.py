"""Figures for the MOSS-Lite all-AOI LAS run (reads runs/moss-las/results.json and objects)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from shapely.geometry import shape

from subgrid.corridor_data import load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'runs' / 'moss-las'
FIG = OUT / 'figures'
# Default validated categorical slots (light mode), in fixed order.
S1C, S2C, S3C, S4C = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
SPLIT_NAME = {'dev': 'Development (29 AOIs)', 'test_se': 'South-east (10 AOIs)', 'test_v5': 'v5 test (4 × 100 km²)'}
MAP_NAME = {'MOSS_max': 'MOSS-Lite (10 m max)', 'MOSS_mean': 'MOSS-Lite (10 m mean)', 'V5_LAS': 'v5 U-Net LAS'}

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False})


def spans(res):
    sp = load(OUT / 'spans.json')['spans']
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bins = np.arange(0, 610, 20)
    for vc, col, lab in (('hv', S1C, '≥ 110 kV'), ('mv', S2C, '< 110 kV or unknown')):
        m = [s['m'] for s in sp if s['split'] == 'dev' and s['vcls'] == vc and 5 < s['m'] < 1000]
        ax.hist(m, bins=bins, histtype='step', lw=2, color=col, label=f'{lab} (n = {len(m)})')
    for k, ls in (('mv', ':'), ('all', '--'), ('hv', '-')):
        ax.axvline(res['spacing_dev_osm'][k]['mean_m'], color=INK2, ls=ls, lw=1)
    ax.set_xlabel('Span between consecutive OSM towers/poles (m)')
    ax.set_ylabel('Spans')
    ax.set_title('OSM span lengths, development AOIs (vertical lines: mean < 110 kV, pooled, ≥ 110 kV)', fontsize=8.5, color=INK)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / 'span_lengths.png', dpi=160)


def sweep(res):
    keys = [('MOSS_max', S1C), ('V5_LAS', S2C)]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for j, sp in enumerate(('dev', 'test_se', 'test_v5')):
        for i, (metric, title) in enumerate((('power', 'Power lines'), ('all_pos', 'All LAS classes'))):
            ax = axs[i, j]
            for key, col in keys:
                sw = res['sweep'].get(f'{key}|{sp}')
                if not sw:
                    continue
                L = [r['L_min_m'] for r in sw]
                ax.plot(L, [r[f'correctness_{"power" if metric == "power" else "pos"}'] for r in sw], color=col, lw=2,
                        label=f'{MAP_NAME[key]} correctness')
                ax.plot(L, [r[f'completeness_{metric}'] for r in sw], color=col, lw=2, ls='--',
                        label=f'{MAP_NAME[key]} completeness')
            for k, ls in (('mv', ':'), ('all', '--'), ('hv', '-')):
                ax.axvline(res['rules_m'][f'N5_{k}'], color=INK2, lw=0.8, ls=ls)
            ax.set_ylim(0, 1)
            ax.set_title(f'{title}: {SPLIT_NAME[sp]}', fontsize=8.5, color=INK)
            if i == 1:
                ax.set_xlabel('Minimum chain length L_min (m)')
            if j == 0:
                ax.set_ylabel('Score')
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, fontsize=8)
    fig.suptitle('Length filter sweep (grey lines: L_min = 4 × mean span, < 110 kV / pooled / ≥ 110 kV)', fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG / 'filter_sweep.png', dpi=160)


def ecdf(ax, v, col, lab, ls='-'):
    v = np.sort(np.asarray([x for x in v if x is not None and np.isfinite(x)]))
    if len(v) < 3:
        return
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=2, ls=ls, label=f'{lab} (n = {len(v)})')


def s1_features(res):
    rows = load(OUT / 'objects.json')['rows']
    L = res['rules_m']['N5_all']
    feats = [('vv_contrast_db', 'VV centre − flanks (dB)'), ('vv_max_excess_db', 'VV max excess over 200 m median (dB)'),
             ('moss_med', 'MOSS-Lite road probability along object'), ('chain_m', 'Chain length (m)')]
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.8))
    for i, (Lmin, tag) in enumerate(((0.0, 'all objects'), (L, f'chains ≥ {L:.0f} m'))):
        R = [r for r in rows if r['map'] == 'V5_LAS' and r['chain_m'] >= Lmin and r.get('vv_centre_db') is not None]
        for j, (f, lab) in enumerate(feats):
            ax = axs[i, j]
            for cls, col, name in (('power_hv', S1C, '≥ 110 kV power'), ('power_mv', S2C, '< 110 kV power'),
                                   ('road', S3C, 'road'), ('none', S4C, 'unmatched')):
                ecdf(ax, [r.get(f) for r in R if r['truth'] == cls], col, name)
            ax.set_xlabel(lab)
            if f == 'chain_m':
                ax.set_xscale('log')
            if j == 0:
                ax.set_ylabel(f'v5 LAS objects, {tag}\nshare of objects ≤ x')
            ax.legend(fontsize=6.5, loc='lower right')
    fig.suptitle('v5 LAS objects on the 33 AOIs with v5 maps, by reference class: Sentinel-1 RTC (Jun–Aug 2025 mean), MOSS-Lite and length',
                 fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / 's1_object_ecdf.png', dpi=160)


def towers():
    T = load(OUT / 'towers.json')['towers']
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, pol in zip(axs, ('vv', 'vh')):
        for vc, col, name in (('hv', S1C, '≥ 110 kV'), ('mv', S2C, '< 110 kV')):
            e = np.concatenate([np.array(t.get(f'{pol}_span_ends', []), float)[np.array(t['span_vcls']) == vc] for t in T if t['span_vcls']])
            m = np.concatenate([np.array(t.get(f'{pol}_span_mid', []), float)[np.array(t['span_vcls']) == vc] for t in T if t['span_vcls']])
            ok = np.isfinite(e) & np.isfinite(m)
            ecdf(ax, e[ok] - m[ok], col, f'{name} spans')
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(f'{pol.upper()}: span-end supports − mid-span (dB)')
        ax.set_ylabel('Share of spans ≤ x')
        ax.legend(fontsize=7, loc='lower right')
    fig.suptitle('Are OSM support positions brighter than mid-span? (all AOIs, RTC Jun–Aug 2025 mean)', fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / 'supports_vs_midspan.png', dpi=160)


def aoi_map(aid, rules):
    md = OUT / 'moss' / aid
    with rasterio.open(md / 'moss_fine_u8.tif') as src:
        big = max(src.shape) > 6000
        b = src.bounds
        if not big:
            u8 = src.read(1)
            p = np.where(u8 == 255, np.nan, u8 / 254)
    if big:                                   # 10 km AOIs: 10 m maximum map keeps thin lines visible
        with rasterio.open(md / 'moss_p10_max.tif') as src:
            p = src.read(1)
            b = src.bounds
    reg = {a['aoi_id']: a for a in load(OUT / 'aois.json')['aois']}[aid]
    ref = load(Path(reg['labels']) / f'{aid}_reference_epsg3301.geojson')['features']
    obj = load(OUT / 'objects' / f'{aid}_objects_epsg3301.geojson')['features']
    keys = ['MOSS_max'] + (['V5_LAS'] if any(f['properties']['map'] == 'V5_LAS' for f in obj) else [])
    n = 1 + len(keys)
    asp = (b.top - b.bottom) / (b.right - b.left)
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 5.2 * asp + 0.7))
    ext = (b.left, b.right, b.bottom, b.top)
    for ax in axs:
        ax.imshow(p, cmap='Greys', vmin=0, vmax=1, extent=ext, interpolation='antialiased' if big else 'nearest')
        ax.set_xlim(b.left, b.right)
        ax.set_ylim(b.bottom, b.top)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    def draw(ax, g, **kw):
        for ln in ([g] if g.geom_type == 'LineString' else getattr(g, 'geoms', [])):
            x, y = ln.xy
            ax.plot(x, y, **kw)
    for f in ref:
        c = f['properties']['cls']
        if c in (1, 2):
            draw(axs[0], shape(f['geometry']), color=S1C, lw=2.0)
        elif c in (3, 4):
            draw(axs[0], shape(f['geometry']), color=S3C, lw=0.8)
    for ax, key in zip(axs[1:], keys):
        for f in obj:
            if f['properties']['map'] != key:
                continue
            kept = f['properties']['kept_N5_all']
            draw(ax, shape(f['geometry']), color=S2C if kept else S1C, lw=1.8 if kept else 1.0)
        ax.set_title(f'{MAP_NAME[key]} objects: chain ≥ {rules["N5_all"]:.0f} m kept (orange), shorter rejected (blue)',
                     fontsize=7.5, color=INK)
    bg = '10 m max' if big else '0.6 m'
    axs[0].set_title(f'{aid}: MOSS-Lite {bg} road probability (grey); mapped power (blue), roads (aqua)', fontsize=7.5, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f'map_{aid}.png', dpi=150)
    plt.close(fig)


def probe_check():
    """Compare the 19 Dec probe patch with the all-AOI mosaic over the same 600 m patch."""
    pr = ROOT / 'runs' / 'moss-lite-probe-20261219' / 'output' / 'road_probability.tif'
    with rasterio.open(pr) as src:
        a = src.read(1)
        b = src.bounds
    with rasterio.open(OUT / 'moss' / 'dev_11' / 'moss_fine_u8.tif') as src:
        win = rasterio.windows.from_bounds(*b, transform=src.transform)
        u = src.read(1, window=win, out_shape=a.shape, resampling=rasterio.enums.Resampling.nearest)
    m = np.where(u == 255, np.nan, u / 254)
    ok = np.isfinite(m)
    r = float(np.corrcoef(a[ok], m[ok])[0, 1])
    agree = float(np.mean((a[ok] >= 0.5) == (m[ok] >= 0.5)))
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, img, t in ((axs[0], a, 'Probe (16 dates, one patch)'), (axs[1], m, 'All-AOI mosaic (per-tile dates, tiles stitched)')):
        ax.imshow(img, cmap='Greys', vmin=0, vmax=1)
        ax.set_title(t, fontsize=8.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f'dev_11 probe patch, 600 × 600 m: Pearson r = {r:.2f}; same side of 0.5 for {agree:.3f} of pixels', fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / 'probe_consistency.png', dpi=150)
    return {'pearson_r': r, 'share_same_side_of_0_5': agree}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', default='dev_22,test_se_01,test_v5_03')
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    res = load(OUT / 'results.json')
    spans(res)
    sweep(res)
    s1_features(res)
    towers()
    for aid in a.maps.split(','):
        aoi_map(aid, res['rules_m'])
    print('probe check', probe_check())


if __name__ == '__main__':
    main()
