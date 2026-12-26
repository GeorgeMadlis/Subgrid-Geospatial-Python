"""Maps for the JEPA + P_v4 route comparison, in the style of the v7 fresh-test maps (power_hv_figures).

    python -m subgrid.jepa_compare_figures --part outer --out <dir>
        <dir>/routes_<part>.jpg  shortlisted paths on Sentinel-2 true colour: P_v4, + dense JEPA, + supervised
        <dir>/probability_<part>.jpg  the P_v4 and P_v4 + dense JEPA probability maps under the mapped lines

Paths are rebuilt with the frozen search (jepa_compare.score_map's steps) and checked against the saved scores.
Each seeded arm is shown at the seed whose coverage on the part shown is the median of its five seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from subgrid import jepa_compare as jc  # noqa: E402
from subgrid import linked_corridors as lc  # noqa: E402
from subgrid import moss_las_eval as las  # noqa: E402
from subgrid.corridor_data import load  # noqa: E402
from subgrid.jepa_wp0 import areas  # noqa: E402
from subgrid.jepa_wp1 import reflectance  # noqa: E402
from subgrid.linear_v5 import extract_nms  # noqa: E402
from subgrid.power_hv_figures import C_PV4, C_REF, C_V5, C_V6  # noqa: E402

RUN = jc.ROOT / 'runs' / 'jepa-compare-20261225'
LABEL = {'A0': 'P_v4 alone', 'A1': '+ dense JEPA', 'C2': '+ supervised (control)'}
MISS = '#ff4f8b'


def median_seed(table, arm):
    vals = sorted((table[f'{arm}_s{s}']['primary_stop'], s) for s in jc.SEEDS)
    return vals[len(vals) // 2][1]


def true_colour(a):
    r, valid, _ = reflectance(a)
    img = np.stack([r[2], r[1], r[0]], -1)
    lo, hi = np.nanpercentile(img, 2), np.nanpercentile(img, 98)
    img = np.clip((img - lo) / (hi - lo), 0, 1) ** 0.8
    t, (h, w) = a['transform'], valid.shape
    ext = [t[2] / 1000, (t[2] + w * t[0]) / 1000, (t[5] + h * t[4]) / 1000, t[5] / 1000]
    return np.nan_to_num(img), ext


def lines(ax, geoms, **kw):
    for g in geoms:
        if g is None or g.is_empty:
            continue
        for part in (g.geoms if hasattr(g, 'geoms') else [g]):
            x, y = np.asarray(part.xy)
            ax.plot(x / 1000, y / 1000, solid_capstyle='round', **kw)


def reference(ax, power, hv, lw=1.0):
    lines(ax, [power], color='#d8d8d8', lw=0.7 * lw, ls=(0, (3, 2)), alpha=0.8, zorder=2)
    lines(ax, [hv], color=C_REF, lw=lw * 3.2, alpha=0.6, zorder=2,
          path_effects=[pe.Stroke(linewidth=lw * 4.4, foreground='#222222', alpha=0.45), pe.Normal()])


def frame(ax, ext, bar_km=0.5):
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    x0, y0 = ext[0] + 0.12, ext[2] + 0.15
    ax.plot([x0, x0 + bar_km], [y0, y0], color='white', lw=2.2, solid_capstyle='butt', zorder=7)
    ax.text(x0 + bar_km / 2, y0 + 0.05, f'{int(bar_km * 1000)} m', color='white', fontsize=6.5, ha='center',
            va='bottom', zorder=7)


def paths(it, p, km2, search):
    """The frozen search: candidates, the shortlist under the primary budget and stop rule."""
    segs = extract_nms(p, it['valid'], it['transform'], eps_log10=0.0)
    linked = list(lc.paths([s['geom'] for s in segs], search['gap_factor'] * search['span_m']))
    cand = [ln for ln, _ in linked]
    order, rows = jc.rank_paths(it, cand)
    chosen = jc.shortlist(order, rows, search['budget_km_per_km2'] * km2 * 1000)
    return [c for c, k in zip(cand, chosen) if k], [c for c, k in zip(cand, chosen) if not k]


def build(part, out):
    protocol = jc.check_stage(RUN / 'stage')
    score = load(RUN / f"score_{'inner' if part == 'inner_val' else 'outer'}" / f'score_{part}.json')
    table, per_map = score['table'], score['per_map']
    shown = {'A0': 'A0', 'A1': f"A1_s{median_seed(table, 'A1')}", 'C2': f"C2_s{median_seed(table, 'C2')}"}
    members = protocol['bundle']['inner' if part == 'inner_val' else 'outer']
    suffix = 'inner_val' if part == 'inner_val' else 'outer_SEALED'
    files = {'A0': jc.REFIT / f'P_v4_{suffix}.npz'}
    files.update({k: RUN / 'fits' / f'{v}_{suffix}.npz' for k, v in shown.items() if k != 'A0'})
    maps = {k: np.load(f) for k, f in files.items()}
    m = load(jc.WP0 / 'split_manifest.json')
    aois = {a['aoi_id']: a for a in load(las.OUT / 'aois.json')['aois']}
    by_id = {a['aoi_id']: a for a in areas()}
    sysmap = protocol['systems'][part]
    # Long corridors first, then short.
    members = sorted(members, key=lambda a: (-len(m['areas'][a]['spans']), a))

    data = {}
    for aid in members:
        it = las.load_item(aois[aid])
        km2 = float(it['valid'].sum()) * abs(it['transform'][0] * it['transform'][4]) / 1e6
        power, hv = jc.osm_lines(by_id[aid])
        img, ext = true_colour(by_id[aid])
        spans = m['areas'][aid]['spans']
        d = {'img': img, 'ext': ext, 'power': power, 'hv': hv, 'spans': spans, 'p': {}, 'paths': {}}
        for k, name in shown.items():
            p = maps[k][aid]
            sel, rest = paths(it, p, km2, protocol['search'])
            flags = jc.covered(sel, jc.span_points(spans), protocol['search']['tolerance_m'])
            if flags.tolist() != per_map[name][aid]['primary_stop']:
                raise SystemExit(f'Rebuilt paths do not reproduce the saved score: {name} {aid}')
            d['p'][k], d['paths'][k] = p, (sel, rest, flags)
        stratum = spans[0]['stratum'] if spans else ''
        systems = sorted({sysmap[str(s['way'])] for s in spans})
        d['head'] = (f"{aid} · {len(spans)} {stratum}-run spans · system {', '.join(systems)}" if spans
                     else f"{aid} · no eligible spans")
        data[aid] = d
        print(aid, {k: int(v[2].sum()) for k, v in d['paths'].items()}, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    n = len(members)
    asp = (data[members[0]]['ext'][3] - data[members[0]]['ext'][2]) / (data[members[0]]['ext'][1] - data[members[0]]['ext'][0])
    W = 3.35
    rows = list(shown)
    fig, axes = plt.subplots(len(rows), n, figsize=(W * n, W * asp * len(rows) + 2.0), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.86, bottom=0.075, wspace=0.03, hspace=0.30)
    for j, aid in enumerate(members):
        d = data[aid]
        for i, k in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(d['img'] * 0.78, extent=d['ext'], interpolation='lanczos')
            reference(ax, d['power'], d['hv'], lw=0.8)
            sel, rest, flags = d['paths'][k]
            lines(ax, rest, color=C_V5, lw=0.9, alpha=0.9, zorder=3)
            lines(ax, sel, color=C_V6, lw=1.7, zorder=4)
            mid = np.array([(np.array(s['a']) + np.array(s['b'])) / 2 for s in d['spans']]) / 1000
            if len(mid):
                ax.scatter(mid[flags, 0], mid[flags, 1], s=11, c='#ffd84d', edgecolors='#222222', linewidths=0.4,
                           zorder=6)
                ax.scatter(mid[~flags, 0], mid[~flags, 1], s=14, marker='x', c=MISS, linewidths=1.0, zorder=6)
            frame(ax, d['ext'])
            title = f"{int(flags.sum())}/{len(flags)} spans covered"
            ax.set_title((d['head'] + '\n' if i == 0 else '') + title, fontsize=7.4, loc='left')
        for i, k in enumerate(rows):
            arm = shown[k]
            seed = '' if k == 'A0' else f', seed {arm.split("_s")[1]}'
            axes[i, 0].set_ylabel(f'{LABEL[k]}{seed}\n{table[arm]["primary_stop"]}/{len(score["spans"])} spans',
                                  fontsize=8.5)
    handles = [Line2D([], [], color=C_REF, lw=3.2, label='mapped ≥110 kV line (OSM)',
                      path_effects=[pe.Stroke(linewidth=4.6, foreground='#555555'), pe.Normal()]),
               Line2D([], [], color='#bbbbbb', lw=0.8, ls=(0, (3, 2)), label='other mapped power line'),
               Line2D([], [], color=C_V6, lw=1.7, label='shortlisted path (within the review budget)'),
               Line2D([], [], color=C_V5, lw=0.9, label='candidate path outside the budget'),
               Line2D([], [], marker='o', ls='', markersize=4.5, markerfacecolor='#ffd84d', markeredgecolor='#222222',
                      label='eligible span, covered'),
               Line2D([], [], marker='x', ls='', markersize=5, markeredgecolor=MISS, markeredgewidth=1.2,
                      label='eligible span, missed')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=8.5)
    pname = 'outer partition (unsealed once)' if part == 'outer' else 'inner validation'
    fig.suptitle(f'JEPA features added to P_v4: shortlisted routes on Sentinel-2 true colour (2025), {pname}\n'
                 f'frozen ridge extraction and linking; budget {protocol["search"]["budget_km_per_km2"]:.3f} km per '
                 f'km², stop rule; seeded arms at their median seed. Five-seed means: '
                 f'P_v4 {score["arm_means"]["A0"]["mean_spans"]:.0f}, + JEPA {score["arm_means"]["A1"]["mean_spans"]:.1f}, '
                 f'+ supervised {score["arm_means"]["C2"]["mean_spans"]:.1f} of {len(score["spans"])} spans',
                 fontsize=10, y=0.985)
    f1 = out / f'routes_{part}.jpg'
    fig.savefig(f1, dpi=170, pil_kwargs={'quality': 88})
    plt.close(fig)
    print('saved', f1)

    prow = ['A0', 'A1']
    fig, axes = plt.subplots(len(prow), n, figsize=(W * n, W * asp * len(prow) + 1.1), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.95, top=0.86, bottom=0.03, wspace=0.03, hspace=0.12)
    for j, aid in enumerate(members):
        d = data[aid]
        for i, k in enumerate(prow):
            ax = axes[i, j]
            ax.imshow(np.full(d['img'].shape[:2], 0.0), extent=d['ext'], cmap='gray', vmin=0, vmax=1)
            im = ax.imshow(np.ma.masked_invalid(d['p'][k]), extent=d['ext'], cmap='inferno', vmin=0, vmax=1,
                           interpolation='nearest')
            lines(ax, [d['hv']], color='#7fd3ff', lw=0.6, ls=(0, (4, 4)), alpha=0.9, zorder=3)
            frame(ax, d['ext'])
            if i == 0:
                ax.set_title(d['head'], fontsize=7.4, loc='left')
        for i, k in enumerate(prow):
            arm = shown[k]
            seed = '' if k == 'A0' else f', seed {arm.split("_s")[1]}'
            axes[i, 0].set_ylabel(f'{LABEL[k]}{seed}', fontsize=8.5)
    cax = fig.add_axes([0.958, 0.1, 0.009, 0.65])
    fig.colorbar(im, cax=cax).set_label('power probability', fontsize=8)
    fig.suptitle(f'Probability maps, {pname}: P_v4 alone and P_v4 + dense JEPA features '
                 '(ridges are extracted with hysteresis 0.4 / 0.6); mapped ≥110 kV lines dashed light blue', fontsize=10, y=0.975)
    f2 = out / f'probability_{part}.jpg'
    fig.savefig(f2, dpi=170, pil_kwargs={'quality': 88})
    plt.close(fig)
    print('saved', f2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=['inner_val', 'outer'], default='outer')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    build(args.part, args.out)


if __name__ == '__main__':
    main()
