"""Figures for the power v6 record.

    python -m subgrid.power_hv_figures cross-sections --out <png>   # mean cross-sections, spent v5 areas
    python -m subgrid.power_hv_figures fresh-maps --test runs/power-hv-20261221/test --out <dir>
        # Sentinel-2 maps of the fresh-test detections: <dir>/fresh_maps.jpg and <dir>/fresh_maps_by_area.pdf
    python -m subgrid.power_hv_figures floor-curve --floor runs/power-hv-20261221/floor/floor.json --out <png>
    python -m subgrid.power_hv_figures v7-maps --test runs/power-hv-20261222/test --out <dir>
        # the same maps for the v7 fresh test: <dir>/v7_maps.jpg and <dir>/v7_maps_by_area.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from subgrid import linear_v5 as v5, moss_las_eval as las  # noqa: E402
from subgrid.corridor_data import load  # noqa: E402
from subgrid.power_metrics import maps_for  # noqa: E402
from subgrid.power_span_profiles import OFFS, span_summary  # noqa: E402
from subgrid.power_spans import runs  # noqa: E402

NAMES = {'34920714': 'Balti EJ–Aruküla 330 kV', '34935443': 'Püssi–Rakvere 330 kV',
         '931165903': 'unnamed 110 kV', '264955493': 'Tartu–Sindi 330 kV', '262236474': 'Aulepa–Taebla 110 kV',
         '34882446': 'Jõgeva–Põdra 110 kV', '34882448': 'Põdra–Põltsamaa 110 kV'}


def cross_sections(out):
    groups = [g for g in runs(load(las.OUT / 'aois.json')['aois'])
              if g[0]['split'] == 'test_v5' and g[1][0]['vcls'] == 'hv' and len(g[1]) >= 10]
    items = {it['aid']: it for it in v5.load_test_items()}
    fig, axes = plt.subplots(1, len(groups), figsize=(3.0 * len(groups), 3.4), sharey=True)
    for ax, (a, spans, xy) in zip(axes, groups):
        it = items[a['aoi_id']]
        L, P4, PW = maps_for(a['aoi_id'], False)
        R = {'LAS': L, 'POW': PW, 'PV4': P4, 'tree': it['layers']['wc_tree']}
        acc = {k: [] for k in R}
        for j in range(len(spans)):
            _, S = span_summary(it, R | {'ndvi': it['layers']['NDVI'], 'myndvi': it['layers']['myNDVI_med'],
                                         'crop': it['layers']['wc_crop']}, xy[j], xy[j + 1])
            for k in R:
                acc[k].append(S[k])
        m = {k: np.nanmean(np.vstack(v), 0) for k, v in acc.items()}
        ax.fill_between(OFFS, 0, m['tree'], color='#2e7d32', alpha=0.18, lw=0, label='WorldCover tree')
        ax.plot(OFFS, m['PV4'], color='#e65100', lw=1.8, label='P_v4')
        ax.plot(OFFS, m['LAS'], color='#1565c0', lw=1.8, label='LAS U-Net')
        ax.plot(OFFS, m['POW'], color='#6a1b9a', lw=1.8, label='power U-Net')
        ax.axvspan(-40, 40, color='0.85', alpha=0.4, lw=0)
        ax.axvline(0, color='k', lw=0.6)
        way = str(spans[0]['way'])
        ax.set_title(f"{a['aoi_id'].replace('test_v5_', 'v5 ')}\n{NAMES.get(way, way)} · {len(spans)} spans", fontsize=8.5)
        ax.set_xlabel('offset from mapped axis (m)', fontsize=8)
        ax.set_xlim(-150, 150)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel('mean probability / tree fraction', fontsize=8)
    axes[-1].legend(fontsize=7, loc='upper right', frameon=False)
    fig.suptitle('Mean cross-sections of the seven long ≥110 kV routes; grey band = 40 m tolerance', fontsize=9.5)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print('saved', out)


# Colours: mapped reference neutral white; outputs from the first validated categorical slots (dark steps, which
# read on imagery): orange = v6, aqua = dropped by v6 (v5 only), blue = P_v4 + NFA.
C_REF, C_V6, C_V5, C_PV4 = '#ffffff', '#e76624', '#00a888', '#338ced'


def _true_colour(aid):
    import rasterio
    from subgrid import power_hv_data as fd
    m = load(fd.AOIS / aid / 'manifest.json')
    off = m['layers']['sentinel2']['boa_offset']
    with rasterio.open(fd.AOIS / aid / 's2.tif') as r:
        names = list(r.descriptions)
        img = np.stack([r.read(names.index(b) + 1).astype('float32') for b in ('B04', 'B03', 'B02')], -1)
        b = r.bounds
    img = np.where(img > 0, (img + off) / 10000.0, np.nan)
    lo, hi = np.nanpercentile(img, 2), np.nanpercentile(img, 98)
    img = np.clip((img - lo) / (hi - lo), 0, 1) ** 0.8
    return np.nan_to_num(img), [b.left / 1000, b.right / 1000, b.bottom / 1000, b.top / 1000], \
        m['layers']['sentinel2']['acquisition_datetime'][:10]


def _lines(ax, geoms, **kw):
    for g in geoms:
        for part in (g.geoms if hasattr(g, 'geoms') else [g]):
            x, y = np.asarray(part.xy)
            ax.plot(x / 1000, y / 1000, solid_capstyle='round', **kw)


def _layers(test, e):
    from shapely.geometry import box, shape
    from subgrid import power_hv_data as fd
    aid = e['aoi_id']
    clip = box(*e['bounds'])
    ref = [shape(f['geometry']).intersection(clip)
           for f in load(fd.LABELS / f'{aid}_reference_epsg3301.geojson')['features'] if f['properties']['cls'] == 1]
    ref = [g for g in ref if not g.is_empty]
    segs = load(test / 'segments' / f'{aid}_epsg3301.geojson')['features']
    out = {k: [shape(f['geometry']) for f in segs if f['properties']['output'] == k] for k in ('v6', 'v5', 'P_v4_nfa')}
    v6 = {g.wkb for g in out['v6']}
    v5_only = [g for g in out['v5'] if g.wkb not in v6]
    if len(out['v5']) - len(v5_only) != len(out['v6']):
        raise ValueError(f'{aid}: v6 segments are not a subset of v5')
    return ref, out['v6'], v5_only, out['P_v4_nfa']


def _ref(ax, ref, lw=1.0):
    import matplotlib.patheffects as pe
    _lines(ax, ref, color=C_REF, lw=lw * 3.2, alpha=0.6, zorder=2,
           path_effects=[pe.Stroke(linewidth=lw * 4.4, foreground='#222222', alpha=0.45), pe.Normal()])


def _overlay(ax, ref, v6, v5_only, pv4=None, lw=1.0):
    _ref(ax, ref, lw)
    if pv4 is not None:
        _lines(ax, pv4, color=C_PV4, lw=lw * 0.9, zorder=3)
    _lines(ax, v5_only, color=C_V5, lw=lw * 1.1, zorder=4)
    _lines(ax, v6, color=C_V6, lw=lw * 1.6, zorder=5)


def _frame(ax, ext):
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


def _scalebar(ax, ext):
    x0, y0 = ext[0] + 0.4, ext[2] + 0.5
    ax.plot([x0, x0 + 2], [y0, y0], color='white', lw=2.5, solid_capstyle='butt', zorder=6)
    ax.text(x0 + 1, y0 + 0.25, '2 km', color='white', fontsize=6.5, ha='center', va='bottom', zorder=6)


def fresh_maps(test, out):
    import io
    from PIL import Image
    from matplotlib.lines import Line2D
    from subgrid import power_hv_data as fd
    res = load(test / 'results.json')
    cohort = load(fd.COHORT)['aois']
    order = [e for e in cohort if e['stratum'] == '>=220 kV'] + [e for e in cohort if e['stratum'] == '110 kV']
    per = res['per_area']
    import matplotlib.patheffects as pe
    handles = [Line2D([], [], color=C_REF, lw=3.2, label='mapped ≥110 kV line (ETAK/OSM)',
                      path_effects=[pe.Stroke(linewidth=4.6, foreground='#555555'), pe.Normal()]),
               Line2D([], [], color=C_V6, lw=1.6, label='v6 detection (p ≥ 0.8)'),
               Line2D([], [], color=C_V5, lw=1.1, label='v5 only (0.5 ≤ p < 0.8)')]

    def title(e, full=False):
        a = e['aoi_id']
        v6, v5 = per['v6'][a], per['v5'][a]
        name = '; '.join(e['names'])
        name = name if full or len(name) <= 46 else name[:45] + '…'
        return (f"{a.replace('fresh_hv_', 'fresh ')} · {e['stratum'].replace('>=', '≥')}\n{name}\n"
                f"F_hv v6 {v6['F_hv']:.2f} (C {v6['C_hv']:.2f}, K {v6['K_hv']:.2f}) · v5 {v5['F_hv']:.2f}")

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(16, 10.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.06, wspace=0.04, hspace=0.21)
    for ax, e in zip(axes.flat, order):
        img, ext, date = _true_colour(e['aoi_id'])
        ref, v6, v5_only, _ = _layers(test, e)
        ax.imshow(img * 0.78, extent=ext, interpolation='lanczos')
        _overlay(ax, ref, v6, v5_only, lw=0.8)
        _frame(ax, ext)
        _scalebar(ax, ext)
        ax.set_title(title(e), fontsize=7.6, loc='left')
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9)
    pooled = res['pooled']
    fig.suptitle('Fresh ≥110 kV test: detections on Sentinel-2 true colour (summer 2025), eight 10 × 10 km areas; '
                 f"pooled F_hv v6 {pooled['v6']['F_hv']:.3f}, v5 {pooled['v5']['F_hv']:.3f}", fontsize=11, y=0.985)
    fig.savefig(out / 'fresh_maps.jpg', dpi=170, pil_kwargs={'quality': 88})
    plt.close(fig)
    print('saved', out / 'fresh_maps.jpg')

    pages = []
    if True:
        for e in order:
            img, ext, date = _true_colour(e['aoi_id'])
            ref, v6, v5_only, pv4 = _layers(test, e)
            fig, axs = plt.subplots(1, 3, figsize=(16.5, 6.4))
            axs[0].imshow(img, extent=ext, interpolation='lanczos')
            axs[0].set_title(f'Sentinel-2 true colour, {date}', fontsize=9, loc='left')
            axs[1].imshow(img * 0.78, extent=ext, interpolation='lanczos')
            _overlay(axs[1], ref, v6, v5_only, lw=1.0)
            axs[1].set_title('v6 and v5 detections over the mapped line', fontsize=9, loc='left')
            axs[2].imshow(img * 0.78, extent=ext, interpolation='lanczos')
            _ref(axs[2], ref)
            _lines(axs[2], pv4, color=C_PV4, lw=0.9, zorder=3)
            axs[2].set_title('pixel baseline P_v4 + NFA (no Stage B)', fontsize=9, loc='left')
            for ax in axs:
                _frame(ax, ext)
                _scalebar(ax, ext)
            a = e['aoi_id']
            r = {k: per[k][a] for k in ('v6', 'v5', 'P_v4_nfa')}
            fig.suptitle(title(e, full=True).replace('\n', ' · ', 1).split('\nF_hv')[0], fontsize=11, x=0.01, ha='left')
            txt = '   '.join(f"{lab}: C {r[k]['C_hv']:.2f}  K {r[k]['K_hv']:.2f}  F {r[k]['F_hv']:.2f}  "
                           f"{r[k]['detected_km']:.0f} km" for k, lab in
                           (('v6', 'v6'), ('v5', 'v5'), ('P_v4_nfa', 'P_v4 + NFA')))
            fig.legend(handles=handles + [Line2D([], [], color=C_PV4, lw=0.9, label='P_v4 + NFA detection')],
                       loc='lower left', ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.01, 0.0))
            fig.text(0.99, 0.015, txt, ha='right', fontsize=8.5)
            fig.tight_layout(rect=(0, 0.06, 1, 0.95))
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=170)
            plt.close(fig)
            pages.append(Image.open(buf).convert('RGB'))
    pages[0].save(out / 'fresh_maps_by_area.pdf', save_all=True, append_images=pages[1:], resolution=170,
                  quality=85)
    print('saved', out / 'fresh_maps_by_area.pdf')


def v7_maps(test, out):
    """Composite and per-area maps for the v7 fresh test: v7 (orange) over v5 at 0.5 (aqua) and the mapped line."""
    import io
    import matplotlib.patheffects as pe
    from PIL import Image
    from matplotlib.lines import Line2D
    from shapely.geometry import box, shape
    from subgrid import power_hv_data as fd
    fd.configure('v7')
    res = load(test / 'results.json')
    per, P = res['per_area'], res['protocol']
    cohort = [e for e in load(fd.COHORT)['aois'] if e['aoi_id'] in per['v7']]
    order = [e for e in cohort if e['stratum'] == '>=220 kV'] + [e for e in cohort if e['stratum'] == '110 kV']

    def layers(e):
        aid = e['aoi_id']
        clip = box(*e['bounds'])
        ref = [shape(f['geometry']).intersection(clip)
               for f in load(fd.LABELS / f'{aid}_reference_epsg3301.geojson')['features'] if f['properties']['cls'] == 1]
        segs = load(test / 'segments' / f'{aid}_epsg3301.geojson')['features']
        o = {k: [shape(f['geometry']) for f in segs if f['properties']['output'] == k] for k in ('v7', 'v5', 'P_v4_nfa')}
        return [g for g in ref if not g.is_empty], o

    handles = [Line2D([], [], color=C_REF, lw=3.2, label='mapped ≥110 kV line (ETAK/OSM)',
                      path_effects=[pe.Stroke(linewidth=4.6, foreground='#555555'), pe.Normal()]),
               Line2D([], [], color=C_V6, lw=1.6, label=f"v7 detection (W300, hv truth, p ≥ {P['v7_tau']})"),
               Line2D([], [], color=C_V5, lw=1.1, label='v5 detection (p ≥ 0.5)')]

    def title(e, full=False):
        a = e['aoi_id']
        m7, m5 = per['v7'][a], per['v5'][a]
        name = '; '.join(e['names'])
        name = name if full or len(name) <= 52 else name[:51] + '…'
        return (f"{a.replace('fresh_v7_', 'v7 area ')} · {e['stratum'].replace('>=', '≥')}\n{name}\n"
                f"v7 C {m7['C_hv']:.2f}, K {m7['K_hv']:.2f} · v5 C {m5['C_hv']:.2f}, K {m5['K_hv']:.2f}")

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 10.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.06, wspace=0.04, hspace=0.21)
    for ax, e in zip(axes.flat, order):
        img, ext, _ = _true_colour(e['aoi_id'])
        ref, o = layers(e)
        ax.imshow(img * 0.78, extent=ext, interpolation='lanczos')
        _ref(ax, ref, 0.8)
        _lines(ax, o['v5'], color=C_V5, lw=0.9, zorder=4)
        _lines(ax, o['v7'], color=C_V6, lw=1.3, zorder=5)
        _frame(ax, ext)
        _scalebar(ax, ext)
        ax.set_title(title(e), fontsize=7.8, loc='left')
    for ax in list(axes.flat)[len(order):]:
        ax.axis('off')
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9)
    pv7, pv5 = res['pooled']['v7'], res['pooled']['v5']
    fig.suptitle(f'v7 fresh ≥110 kV test: detections on Sentinel-2 true colour (summer 2025), {len(order)} areas of '
                 f"10 × 10 km\npooled v7 C {pv7['C_hv']:.3f}, K {pv7['K_hv']:.3f} · v5 C {pv5['C_hv']:.3f}, "
                 f"K {pv5['K_hv']:.3f}", fontsize=11, y=0.985)
    fig.savefig(out / 'v7_maps.jpg', dpi=170, pil_kwargs={'quality': 88})
    plt.close(fig)
    print('saved', out / 'v7_maps.jpg')
    pages = []
    for e in order:
        img, ext, date = _true_colour(e['aoi_id'])
        ref, o = layers(e)
        fig, axs = plt.subplots(1, 3, figsize=(16.5, 6.4))
        axs[0].imshow(img, extent=ext, interpolation='lanczos')
        axs[0].set_title(f'Sentinel-2 true colour, {date}', fontsize=9, loc='left')
        for ax, k, col, lw, lab in ((axs[1], 'v7', C_V6, 1.3, 'v7 detections'),
                                    (axs[2], 'v5', C_V5, 1.1, 'v5 detections (comparator)')):
            ax.imshow(img * 0.78, extent=ext, interpolation='lanczos')
            _ref(ax, ref)
            _lines(ax, o[k], color=col, lw=lw, zorder=5)
            ax.set_title(f'{lab} over the mapped line', fontsize=9, loc='left')
        for ax in axs:
            _frame(ax, ext)
            _scalebar(ax, ext)
        a = e['aoi_id']
        fig.suptitle(title(e, full=True).replace('\n', ' · ', 1).split('\nv7 C')[0], fontsize=11, x=0.01, ha='left')
        txt = '   '.join(f"{lab}: C {per[k][a]['C_hv']:.2f}  K {per[k][a]['K_hv']:.2f}  F {per[k][a]['F_hv']:.2f}  "
                       f"{per[k][a]['detected_km']:.0f} km" for k, lab in
                       (('v7', 'v7'), ('v5', 'v5'), ('v5@0.55', 'v5 at 0.55'), ('P_v4_nfa', 'P_v4 + NFA')))
        fig.legend(handles=handles, loc='lower left', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.01, 0.0))
        fig.text(0.99, 0.015, txt, ha='right', fontsize=8.5)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=170)
        plt.close(fig)
        pages.append(Image.open(buf).convert('RGB'))
    pages[0].save(out / 'v7_maps_by_area.pdf', save_all=True, append_images=pages[1:], resolution=170, quality=85)
    print('saved', out / 'v7_maps_by_area.pdf')


def floor_curve(floor_json, out):
    """Pooled C_hv against K_hv over thresholds, 12 spent areas held out in turn; floor and chosen point marked."""
    r = load(floor_json)
    ref, ch = r['reference'], r['choice']
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for k, sc in r['scores'].items():
        if k in ('W150_y5_dev29', ch['config']):
            continue
        ax.plot([sc[str(t)]['C_hv'] for t in r['taus']], [sc[str(t)]['K_hv'] for t in r['taus']],
                color='#c8c8c8', lw=1.0, zorder=1)
    series = (('W150_y5_dev29', '#257de0', 'v5 model (W150, power truth, 29 areas)'),
              (ch['config'], '#f47230', f"chosen: {ch['config'].replace('_', ', ').replace('dev29+large', '29 + spent areas')}"))
    for k, col, lab in series:
        sc = r['scores'][k]
        ax.plot([sc[str(t)]['C_hv'] for t in r['taus']], [sc[str(t)]['K_hv'] for t in r['taus']], color=col, lw=2,
                label=lab, zorder=3)
    ax.axvline(ref['floor'], color='#666666', lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(ref['floor'] - 0.008, 0.80, f"floor C_hv ≥ {ref['floor']:.3f}\n(v5 at 0.5 − 0.03)", ha='right', va='top',
            fontsize=8, color='#444444')
    pts = ((ref['v5@0.5'], 'v5, τ 0.5', '#257de0', (8, -14)), (ref['v6 (v5@0.8)'], 'v6, τ 0.8', '#257de0', (8, 4)),
           (r['scores'][ch['config']][str(ch['tau'])], f"chosen, τ {ch['tau']}", '#f47230', (8, 4)))
    for m, lab, col, off in pts:
        ax.plot(m['C_hv'], m['K_hv'], 'o', ms=8, color=col, mec='white', mew=2, zorder=4)
        ax.annotate(f"{lab}: C {m['C_hv']:.2f}, K {m['K_hv']:.2f}", (m['C_hv'], m['K_hv']), xytext=off,
                    textcoords='offset points', fontsize=8, color='#191919')
    ax.plot([], [], color='#c8c8c8', lw=1, label='other six configurations')
    ax.set_xlabel('completeness C_hv (pooled, held-out areas)', fontsize=9)
    ax.set_ylabel('correctness K_hv', fontsize=9)
    ax.set_xlim(0.2, 0.92)
    ax.set_ylim(0, 0.9)
    ax.grid(color='#eeeeee', lw=0.8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc='upper right')
    ax.set_title('Thresholds 0.05–0.95 on the 12 spent areas, each held out in turn', fontsize=9.5, loc='left')
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print('saved', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('cross-sections')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('fresh-maps')
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('v7-maps')
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('floor-curve')
    p.add_argument('--floor', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'cross-sections':
        cross_sections(a.out)
    elif a.cmd == 'v7-maps':
        v7_maps(a.test, a.out)
    elif a.cmd == 'floor-curve':
        floor_curve(a.floor, a.out)
    else:
        fresh_maps(a.test, a.out)


if __name__ == '__main__':
    main()
