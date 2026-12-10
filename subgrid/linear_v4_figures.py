"""Figures for the v4 linear-structure experiment.

  python -m subgrid.linear_v4_figures [--aois parnu torva dev_22 dev_12]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from shapely.geometry import shape

from subgrid.corridor_data import load
from subgrid.corridor_ml_v3 import postprocess_v3
from subgrid.linear_v4_data import AOIS_DIR, OUT_DIR

FIG = OUT_DIR / 'figures'
CLS_COL = {'power_hv': '#e41a1c', 'power_mv': '#ff7f00', 'road_major': '#ffff33', 'road_minor': '#f7f7f7',
           'rail': '#984ea3', 'cutline': '#4daf4a', 'pipeline': '#a65628', 'ditch_wide': '#377eb8'}
PRED_COL = {'power': '#e41a1c', 'road': '#ffff33', 'rail': '#984ea3', 'cutline': '#4daf4a', 'pipeline': '#a65628',
            'ditch': '#377eb8', 'other_line': '#999999', 'none': '#f781bf'}


def true_colour(aid):
    with rasterio.open(AOIS_DIR / aid / 's2.tif') as src:
        names = list(src.descriptions)
        arr = src.read().astype('float32')
        b = src.bounds
    rgb = np.stack([arr[names.index(k)] for k in ('B04', 'B03', 'B02')], -1)
    lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
    return np.clip((rgb - lo) / (hi - lo), 0, 1), (b.left, b.right, b.bottom, b.top)


def draw_lines(ax, feats, colour_of, lw=1.2, ls_of=None):
    for f in feats:
        g = shape(f['geometry'])
        col = colour_of(f['properties'])
        if col is None:
            continue
        for ln in ([g] if g.geom_type == 'LineString' else getattr(g, 'geoms', [])):
            if ln.geom_type != 'LineString':
                continue
            x, y = ln.xy
            ax.plot(x, y, color=col, lw=lw, ls=(ls_of(f['properties']) if ls_of else '-'))


def aoi_figure(aid):
    rgb, ext = true_colour(aid)
    ref = load(OUT_DIR / 'labels' / f'{aid}_reference_epsg3301.geojson')['features']
    seg = load(OUT_DIR / 'segments' / f'{aid}_stageB_epsg3301.geojson')['features']
    pL = np.load(OUT_DIR / 'oof' / 'L_v4.npz')[aid]
    pP = np.load(OUT_DIR / 'oof' / 'P_v3.npz')[aid]
    detP = postprocess_v3(pP, 0.55, 0, 250, 80.0)
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.6), constrained_layout=True)
    for ax in axs:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
    axs[0].imshow(rgb, extent=ext)
    draw_lines(axs[0], ref, lambda p: CLS_COL.get(p['cls_name'], '#bbbbbb'),
               ls_of=lambda p: '-' if p['cls_name'] in CLS_COL else ':', lw=1.0)
    axs[0].set_title(f'{aid}: S2 2025 + ETAK/OSM reference (dotted = ignored class)')
    axs[0].legend(handles=[Line2D([], [], color=c, lw=2, label=k) for k, c in CLS_COL.items()],
                  fontsize=7, loc='lower left', framealpha=0.7)
    im = axs[1].imshow(pL, extent=ext, cmap='magma', vmin=0, vmax=1)
    axs[1].set_title('L_v4 out-of-fold P(linear structure)')
    fig.colorbar(im, ax=axs[1], shrink=0.7)
    axs[2].imshow(rgb, extent=ext, alpha=0.55)
    draw_lines(axs[2], seg, lambda p: PRED_COL.get(p.get('pred') or 'none'), lw=1.8)
    axs[2].set_title('Stage A candidates (log10 NFA < 8) coloured by Stage B class')
    axs[2].legend(handles=[Line2D([], [], color=c, lw=2, label=k) for k, c in PRED_COL.items()],
                  fontsize=7, loc='lower left', framealpha=0.7)
    axs[3].imshow(rgb, extent=ext, alpha=0.55)
    axs[3].contour(np.flipud(detP.astype(float)), levels=[0.5], colors='#00e5ff', linewidths=0.9,
                   extent=ext, origin='lower')
    draw_lines(axs[3], ref, lambda p: CLS_COL[p['cls_name']] if p['cls_name'] in ('power_hv', 'power_mv') else None, lw=1.0)
    axs[3].set_title('v3-style power-only model (P_v3, v3 post-processing)')
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'map_{aid}.png', dpi=110)
    plt.close(fig)


def summary_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    r = load(OUT_DIR / 'results_v4.json')
    tags = [t for t in r['lines']]
    comp = [r['lines'][t]['completeness_all_pos'] for t in tags]
    corr = [r['lines'][t]['correctness_pos'] for t in tags]
    pcomp = [r['lines'][t]['completeness_power'] for t in tags]
    pcorr = [r['lines'][t]['correctness_power'] for t in tags]
    y = np.arange(len(tags))
    fig, axs = plt.subplots(1, 2, figsize=(15, 0.45 * len(tags) + 2), constrained_layout=True, sharey=True)
    axs[0].barh(y - 0.2, comp, 0.4, label='completeness (all LAS)', color='#4c72b0')
    axs[0].barh(y + 0.2, corr, 0.4, label='correctness (LAS)', color='#dd8452')
    axs[1].barh(y - 0.2, pcomp, 0.4, label='completeness (power)', color='#4c72b0')
    axs[1].barh(y + 0.2, pcorr, 0.4, label='correctness (power)', color='#dd8452')
    for ax, title in zip(axs, ('All linear structures', 'Power lines')):
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(axis='x', alpha=0.3)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(tags, fontsize=8)
    fig.savefig(FIG / 'line_metrics.png', dpi=120)
    plt.close(fig)

    sb = r['stage_b']
    cm = np.array(sb['confusion_km'])
    row = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    ax.imshow(row, cmap='Blues', vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i, j]:.1f}', ha='center', va='center', fontsize=7,
                    color='white' if row[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(sb['labels'])))
    ax.set_xticklabels(sb['labels'], rotation=45, ha='right')
    ax.set_yticks(range(len(sb['labels'])))
    ax.set_yticklabels(sb['labels'])
    ax.set_xlabel('predicted (Stage B)')
    ax.set_ylabel('reference (ETAK/OSM match)')
    ax.set_title('Stage B segment classes, km (colour = row fraction)')
    fig.savefig(FIG / 'stage_b_confusion.png', dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aois', nargs='*', default=['parnu', 'torva', 'alutaguse', 'dev_22', 'dev_12', 'dev_03'])
    a = ap.parse_args()
    summary_figures()
    for aid in a.aois:
        aoi_figure(aid)


if __name__ == '__main__':
    main()
