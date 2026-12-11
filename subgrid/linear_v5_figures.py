"""Figures for the v5 experiments.

  python -m subgrid.linear_v5_figures dev
  python -m subgrid.linear_v5_figures test
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from shapely.geometry import shape

from subgrid.corridor_data import load
from subgrid.linear_v4 import extract_lines, load_items
from subgrid.linear_v4_figures import CLS_COL, draw_lines, true_colour
from subgrid.linear_v5 import DEV_COHORT, OUT, V4, extract_nms

FIG = OUT / 'figures'
EPS = ['@eps8', '@eps4', '@eps2', '', '@eps-2', '@eps-4', '@eps-8']


def curve(ax, L, tag, kc, kk, **kw):
    pts = [L[tag + e] for e in EPS if tag + e in L]
    if not pts:
        return
    ax.plot([q[kc] for q in pts], [q[kk] for q in pts], marker='o', ms=3.5, **({'ls': '-'} | kw))
    ax.plot(L[tag][kc], L[tag][kk], 's', ms=8, mfc='none', color=kw.get('color'))


def dev_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    r = load(OUT / 'results_v5.json')
    L = r['lines']
    # 1. LAS: skeleton vs NMS, and U-Net variants
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    for tag, col, ls in (('L_v4_nfa', '#4c72b0', '--'), ('L_v4_nms_nfa', '#4c72b0', '-'),
                         ('UNET_L_nfa', '#c44e52', '--'), ('UNET_L_nms_nfa', '#c44e52', '-')):
        curve(axs[0], L, tag, 'completeness_all_pos', 'correctness_pos', color=col, ls=ls, label=tag)
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    v5 = sorted(k for k in L if k.startswith('UNET') and k.endswith('_L_nms_nfa') and '@' not in k and k != 'UNET_L_nms_nfa')
    curve(axs[1], L, 'UNET_L_nms_nfa', 'completeness_all_pos', 'correctness_pos', color='#c44e52', label='UNET_L (v4) NMS')
    for j, tag in enumerate(v5):
        curve(axs[1], L, tag, 'completeness_all_pos', 'correctness_pos', color=cols[(j + 2) % 10], label=tag.replace('_nms_nfa', ' NMS'))
    for ax, t in zip(axs, ('Centrelines: skeleton (dashed) vs ridge NMS (solid)', 'U-Net variants (NMS centrelines)')):
        ax.set_xlabel('completeness (LAS)')
        ax.set_ylabel('correctness (LAS)')
        ax.set_title(t + '\nNFA sweep log10 eps 8 to -8, square = eps 0', fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0.3, 0.95)
    fig.savefig(FIG / 'v5_las_tradeoff.png', dpi=120)
    plt.close(fig)

    # 2. power trade-off
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    curve(ax, L, 'P_v4_nfa', 'completeness_power', 'correctness_power', color='#55a868', label='P_v4 + NFA (sweep)')
    curve(ax, L, 'UNET_P_nfa', 'completeness_power', 'correctness_power', color='#dd8452', label='UNET_P (v4) + NFA')
    for j, tag in enumerate(sorted(k for k in L if k.startswith('UNET') and k.endswith('_P_nfa') and '@' not in k and k != 'UNET_P_nfa')):
        curve(ax, L, tag, 'completeness_power', 'correctness_power', color=cols[(j + 4) % 10], label=tag)
    for cfg, col in (('B_v4features', '#000000'), ('B_v5features', '#777777'), ('B_v4features_union', '#e41a1c'),
                     ('B_v5features_union', '#8172b2')):
        ks = [f'{cfg}_power@p{t}' for t in ('0.3', '0.5', '0.7', '0.8', '0.9') if f'{cfg}_power@p{t}' in L]
        if ks:
            ax.plot([L[k]['completeness_power'] for k in ks], [L[k]['correctness_power'] for k in ks], 'D-', ms=4,
                    color=col, label=f'Stage B {cfg[2:]} (p 0.3 to 0.9)')
    ax.set_xlabel('completeness (power lines)')
    ax.set_ylabel('correctness (power lines)')
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    ax.set_title('Power lines on the 29 development AOIs', fontsize=10)
    fig.savefig(FIG / 'v5_power_tradeoff.png', dpi=120)
    plt.close(fig)

    # 3. edge diagnostic
    E = r['edge_diag']
    keys = [k for k in ('L_v4_nfa', 'L_v4_nms_nfa', 'UNET_L_nfa', 'UNET_L_nms_nfa') if k in E] + \
           [k for k in E if k.startswith('B_') and 'pnone<0.3' in k]
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    y = np.arange(len(keys))
    ax.barh(y, [E[k]['false_on_landcover_edge_frac'] for k in keys], color='#c44e52', label='unmatched length on mapped land-cover edges')
    ax.barh(y, [E[k]['false_on_treeline_frac'] for k in keys], left=[E[k]['false_on_landcover_edge_frac'] for k in keys],
            color='#55a868', label='on tree lines')
    ax.axvline(E[keys[0]]['baseline_negative_area_on_edge_frac'], color='k', ls='--', lw=1,
               label='share of negative area within 20 m of an edge')
    ax.set_yticks(y)
    ax.set_yticklabels([f"{k} ({E[k]['false_km']} km)" for k in keys], fontsize=8)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel('fraction of unmatched detected length within 20 m')
    ax.legend(fontsize=7.5, loc='lower right')
    fig.savefig(FIG / 'v5_edge_diagnostic.png', dpi=120)
    plt.close(fig)

    # 4. maps: skeleton vs NMS on the U-Net map
    items = {it['aid']: it for it in load_items(DEV_COHORT)}
    z = np.load(V4 / 'oof' / 'UNET_L.npz')
    for aid in ('parnu', 'dev_22', 'dev_12'):
        it = items[aid]
        rgb, ext = true_colour(aid)
        p = z[aid]
        sk = [s for s in extract_lines(p, it['valid'], it['transform'], keep_all=True) if s['nfa_log10'] < 0]
        nm = [s for s in extract_nms(p, it['valid'], it['transform'], keep_all=True) if s['nfa_log10'] < 0]
        seg = load(OUT / 'segments' / f'{aid}_stageB_v5_epsg3301.geojson')['features']
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
        for ax in axs:
            ax.imshow(rgb, extent=ext, alpha=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
        draw_lines(axs[0], it['ref'], lambda q: CLS_COL.get(q['cls_name']), lw=1.0)
        axs[0].set_title(f'{aid}: ETAK/OSM reference (positive classes)', fontsize=9)
        axs[0].legend(handles=[Line2D([], [], color=c, lw=2, label=k) for k, c in CLS_COL.items()], fontsize=6,
                      loc='lower left', framealpha=0.7)
        for s in sk:
            axs[1].plot(*s['geom'].xy, color='#00e5ff', lw=1.3)
        for s in nm:
            axs[1].plot(*s['geom'].xy, color='#ff2d95', lw=1.0)
        axs[1].set_title('UNET_L lines at eps 0: skeleton (cyan) vs ridge NMS (magenta)', fontsize=9)
        for f in seg:
            pp = f['properties'].get('p_power') or 0
            if pp >= 0.5:
                g = shape(f['geometry'])
                axs[2].plot(*g.xy, color='#e41a1c', lw=1.8)
            elif (f['properties'].get('p_none') or 1) < 0.3:
                g = shape(f['geometry'])
                axs[2].plot(*g.xy, color='#ffff33', lw=1.0)
        draw_lines(axs[2], it['ref'], lambda q: '#ffffff' if q['cls_name'] in ('power_hv', 'power_mv') else None, lw=0.8)
        axs[2].set_title('Stage B (union candidates, v4 features): p_power >= 0.5 red, other lines with p_none < 0.3 yellow;\nmapped power lines white',
                         fontsize=9)
        fig.savefig(FIG / f'v5_map_{aid}.png', dpi=110)
        plt.close(fig)


def test_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    r = load(OUT / 'results_test_v5.json')
    doc = load(OUT / 'cohort-test.json')
    from subgrid.linear_v5_data import TEST_AOIS
    import rasterio
    th = r['protocol']['stage_b']['power_threshold']
    for e in doc['aois']:
        aid = e['aoi_id']
        with rasterio.open(TEST_AOIS / aid / 's2.tif') as src:
            names = list(src.descriptions)
            arr = src.read().astype('float32')
            b = src.bounds
        rgb = np.stack([arr[names.index(k)] for k in ('B04', 'B03', 'B02')], -1)
        lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
        rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
        ext = (b.left, b.right, b.bottom, b.top)
        ref = load(OUT / 'test_labels' / f'{aid}_reference_epsg3301.geojson')['features']
        seg = load(OUT / 'test_segments' / f'{aid}_epsg3301.geojson')['features']
        fig, axs = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)
        for ax in axs:
            ax.imshow(rgb, extent=ext, alpha=0.65)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
        draw_lines(axs[0], ref, lambda q: CLS_COL.get(q['cls_name']), lw=0.7)
        axs[0].set_title(f'{aid}: ETAK/OSM reference (10 x 10 km)')
        for f in seg:
            g = shape(f['geometry'])
            o = f['properties']['output']
            if o == 'v4_L_v4_skeleton_nfa':
                axs[1].plot(*g.xy, color='#00e5ff', lw=0.7)
            elif o == 'v5_LAS':
                axs[2].plot(*g.xy, color='#ffff33', lw=0.7)
            elif o.startswith('v5_stageB_power'):
                axs[2].plot(*g.xy, color='#e41a1c', lw=1.6)
        axs[1].set_title('v4 baseline: L_v4 skeleton + NFA (eps 0)')
        axs[2].set_title(f'v5 frozen protocol: LAS lines (yellow), Stage B power p >= {th:g} (red)')
        fig.savefig(FIG / f'v5_test_map_{aid}.png', dpi=100)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['dev', 'test'])
    a = ap.parse_args()
    {'dev': dev_figures, 'test': test_figures}[a.which]()


if __name__ == '__main__':
    main()
