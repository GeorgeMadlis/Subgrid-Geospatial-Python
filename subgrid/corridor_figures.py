"""Figures for a subgrid.corridor_ml run (static PNG for Markdown notes)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio
import shapely
from shapely.geometry import box
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score

from subgrid.corridor_ml import load_aoi, build_features, labels, osm_reference

BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#8a8a8a'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
WC = {10: ('Tree cover', '#006400'), 20: ('Shrubland', '#ffbb22'), 30: ('Grassland', '#ffff4c'), 40: ('Cropland', '#f096ff'),
      50: ('Built-up', '#fa0000'), 60: ('Bare', '#b4b4b4'), 80: ('Water', '#0064c8'), 90: ('Wetland', '#0096a0'), 95: ('Mangrove', '#00cf75'), 100: ('Moss', '#fae6a0')}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 160, 'savefig.bbox': 'tight', 'axes.titlesize': 10, 'axes.titleweight': 'bold'})


def rgb(a):
    r = a['refl']; img = np.stack([r['B04'], r['B03'], r['B02']], -1)
    return np.clip(np.nan_to_num(img) / 0.12, 0, 1)


def extent(a):
    t = a['transform']; h, w = a['shape']; return [t.c / 1000, (t.c + w * t.a) / 1000, (t.f + h * t.e) / 1000, t.f / 1000]


def draw_lines(ax, geom, **kw):
    if geom is None or geom.is_empty: return
    for g in (geom.geoms if hasattr(geom, 'geoms') else [geom]):
        x, y = np.asarray(g.xy); ax.plot(x / 1000, y / 1000, **kw)


def map_axes(ax, a, title):
    e = extent(a); ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_title(title, loc='left'); ax.grid(False)
    ax.set_xlabel('Easting (km, EPSG:3301)'); ax.set_ylabel('Northing (km)'); ax.set_aspect('equal'); ax.ticklabel_format(useOffset=False)


def fig_layers(a, y, ref, name, path):
    names, _, X = build_features(a)
    panels = [('True colour (S2, ' + a['manifest']['layers']['sentinel2']['acquisition_datetime'][:10] + ')', rgb(a), None), ('NDVI', X[..., names.index('NDVI')], 'Greys_r'),
              ('SWIR B11 reflectance', X[..., names.index('B11')], 'Greys_r'), ('S1 VH γ0 (dB), 2-month mean', X[..., names.index('VH_dB')], 'Greys_r'),
              ('Line filter on B11 (max)', X[..., names.index('B11_line_max')], 'Greys_r'), ('ESA WorldCover 2021', None, 'wc'), ('Weak labels', None, 'lab')]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.2)); axs = axs.ravel()
    for ax, (t, img, cmap) in zip(axs, panels):
        if cmap == 'wc':
            cls = sorted(WC); cm = ListedColormap([WC[c][1] for c in cls]); norm = BoundaryNorm([c - 0.5 for c in cls] + [cls[-1] + 0.5], len(cls))
            ax.imshow(a['wc'], cmap=cm, norm=norm, extent=extent(a), interpolation='nearest')
            present = [c for c in cls if (a['wc'] == c).any()]
            ax.legend(handles=[Patch(color=WC[c][1], label=WC[c][0]) for c in present], loc='lower left', fontsize=6.5, ncol=2, frameon=True, framealpha=0.85)
        elif cmap == 'lab':
            cm = ListedColormap(['#d9d9d9', '#ffffff', BLUE]); ax.imshow(y, cmap=cm, vmin=-1, vmax=1, extent=extent(a), interpolation='nearest')
            ax.legend(handles=[Patch(color=BLUE, label='Corridor (≤15 m of line)'), Patch(facecolor='#ffffff', edgecolor=TEXT2, label='Background'),
                               Patch(color='#d9d9d9', label='Ignored / invalid')], loc='lower left', fontsize=6.5, frameon=True, framealpha=0.85)
        elif cmap is None: ax.imshow(img, extent=extent(a))
        else:
            lo, hi = np.nanpercentile(img[a['valid']], [2, 98]); ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, extent=extent(a))
        map_axes(ax, a, t)
    draw_lines(axs[0], ref, color='white', lw=1, ls='--')
    axs[-1].axis('off'); axs[-1].text(0, 0.5, f'{name}\n\nAll layers resampled to one\nEPSG:3301 10 m grid.\nDashed white (panel 1):\nOSM power line(s) used as\nweak reference.', color=TEXT, fontsize=9, va='center')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_training(res, path):
    tr = res['train']; c = tr['selected_curves']; st = np.array(tr['stages']); best = res['protocol']['hyperparameters']['max_iter']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, col, lab in [('train_logloss', BLUE, 'Training folds'), ('val_logloss', ORANGE, 'Validation strips')]:
        arr = np.array(c[key])
        for f in arr: a1.plot(st, f, color=col, lw=0.8, alpha=0.35)
        a1.plot(st, arr.mean(0), color=col, lw=2, label=lab); a1.annotate(lab, (st[-1], arr.mean(0)[-1]), xytext=(4, 0), textcoords='offset points', color=TEXT, va='center', fontsize=8)
    a1.set_ylabel('Log-loss (unweighted)'); a1.set_xlabel('Boosting iterations'); a1.set_title('Training progress: loss', loc='left'); a1.legend(loc='upper right')
    arr = np.array(c['val_ap'])
    for f in arr: a2.plot(st, f, color=ORANGE, lw=0.8, alpha=0.35)
    a2.plot(st, arr.mean(0), color=ORANGE, lw=2, label='Validation strips (mean; thin = folds)')
    for ax in (a1, a2): ax.axvline(best, color=TEXT2, lw=1, ls=':'); ax.annotate(f'selected: {best}', (best, ax.get_ylim()[1]), xytext=(3, -10), textcoords='offset points', color=TEXT2, fontsize=8)
    a2.set_ylabel('Average precision'); a2.set_xlabel('Boosting iterations'); a2.set_title('Training progress: validation AP', loc='left'); a2.legend(loc='lower right')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_cv(res, path):
    comp = res['train']['comparison']; fsets = list(dict.fromkeys(v['feature_set'] for v in comp.values()))
    models = [('HGB', BLUE, 'o'), ('RandomForest', ORANGE, 's'), ('LogisticRegression', AQUA, 'D')]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, (m, col, mk) in enumerate(models):
        for i, fs in enumerate(fsets):
            v = comp[f'{m}|{fs}']; yy = i + (j - 1) * 0.22
            ax.plot(v['fold_ap'], [yy] * len(v['fold_ap']), '|', color=col, ms=7, alpha=0.6)
            ax.plot(v['mean_ap'], yy, mk, color=col, ms=8, mec='white', mew=1.5, label=m if i == 0 else None)
            if i == len(fsets) - 1: ax.annotate(f"{v['mean_ap']:.2f}", (v['mean_ap'], yy), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(fsets))); ax.set_yticklabels(fsets); ax.set_xlabel('Average precision, spatial CV on Pärnu (dot = mean, ticks = 4 folds)')
    ax.set_title('Feature sets × models (default hyperparameters)', loc='left'); ax.legend(loc='lower right', ncol=3, bbox_to_anchor=(1, 1.06)); ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_tuning(res, path):
    tun = res['train']['tuning']; sel = res['protocol']['hyperparameters']
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, t in enumerate(tun):
        c = t['config']; is_sel = all(sel[k] == c[k] for k in c)
        ax.plot(t['fold_ap_at_best'], [i] * 4, '|', color=BLUE, ms=7, alpha=0.6)
        ax.plot(t['best_mean_ap'], i, 'o', color=BLUE if is_sel else '#9dc8f7', ms=8, mec='white', mew=1.5)
        ax.annotate(f"{t['best_mean_ap']:.3f} @ {t['best_iter']} it" + ('  ← selected' if is_sel else ''), (max(t['fold_ap_at_best']), i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(tun))); ax.set_yticklabels([f"lr={t['config']['lr']}, leaves={t['config']['leaves']}, min_leaf={t['config']['min_leaf']}" for t in tun])
    ax.set_xlabel('Validation AP at best iteration (dot = mean, ticks = folds)'); ax.set_title('HGB hyperparameter search (selected feature set)', loc='left'); ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_learning(res, path):
    lc = res['train']['learning_curve']; fr = np.array([float(k) for k in lc]); aps = np.array([lc[k]['fold_ap'] for k in lc])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for f, a in zip(fr, aps): ax.plot([f] * len(a), a, '_', color=BLUE, ms=9, alpha=0.6)
    ax.plot(fr, aps.mean(1), '-o', color=BLUE, lw=2, ms=6, mec='white')
    ax.set_xscale('log'); ax.set_xticks(fr); ax.set_xticklabels([f'{int(f * 100)}%' for f in fr]); ax.set_xlabel('Fraction of training-fold pixels used')
    ax.set_ylabel('Validation AP'); ax.set_title('Learning curve (spatial CV, Pärnu)', loc='left')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_curves(arr, base_test, base_train, path):
    lab = arr['yA'] >= 0; lbB = arr['yB'] >= 0
    series = [('Pärnu, out-of-fold (HGB)', arr['yA'][lab] == 1, arr['oofA'][lab], BLUE, '-'),
              ('Alutaguse test (frozen HGB)', arr['yB'][lbB] == 1, np.nan_to_num(arr['pB'])[lbB], ORANGE, '-'),
              ('Alutaguse test, S1 VH contrast baseline', arr['yB'][lbB] == 1, base_test[lbB], GREY, '--')]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, y, s, col, ls in series:
        p, r, _ = precision_recall_curve(y, s); f, t, _ = roc_curve(y, s)
        a1.plot(r, p, color=col, ls=ls, lw=2, label=f'{name} (AP {average_precision_score(y, s):.2f})')
        a2.plot(f, t, color=col, ls=ls, lw=2, label=f'{name} (AUC {roc_auc_score(y, s):.2f})')
        a1.axhline(y.mean(), color=col, lw=0.8, ls=':', alpha=0.8)
    a2.plot([0, 1], [0, 1], color=GRID, lw=1)
    a1.set_xlabel('Recall'); a1.set_ylabel('Precision'); a1.set_title('Precision–recall (dotted = prevalence)', loc='left'); a1.legend(loc='upper right', fontsize=7.5)
    a2.set_xlabel('False-positive rate'); a2.set_ylabel('True-positive rate'); a2.set_title('ROC', loc='left'); a2.legend(loc='lower right', fontsize=7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_test_metrics(res, path):
    keys = ['average_precision', 'f1', 'precision', 'recall', 'iou', 'line_length_recall', 'area_precision_within_45m']
    lbl = ['AP', 'F1', 'Precision', 'Recall', 'IoU', 'Line-length recall (15 m)', 'Detected area ≤45 m of line']
    fr = res['test']['frozen']['HGB (frozen primary)']; ph = res['test']['post_hoc']; ci = fr['bootstrap_95ci']
    series = [('HGB (frozen primary)', fr, BLUE, 'o'), ('RandomForest (post hoc)', ph['RandomForest'], ORANGE, 's'),
              ('LogisticRegression (post hoc)', ph['LogisticRegression'], AQUA, 'D'),
              ('HGB, per-AOI standardised (post hoc)', ph['HGB, per-AOI standardised features'], GREY, 'v'),
              ('S1 VH contrast baseline', ph['S1 VH local contrast (negated)'], GREY, 'x'), ('Random (M0)', ph['Random (M0)'], GREY, '+')]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, (name, m, col, mk) in enumerate(series):
        for i, k in enumerate(keys):
            yy = i + (j - 2.5) * 0.12
            if m.get(k) is None: continue
            if j == 0 and k in ci: ax.plot(ci[k], [yy, yy], color=BLUE, lw=2, alpha=0.5)
            ax.plot(m[k], yy, mk, color=col, ms=7 if mk not in 'x+' else 8, mec='white' if mk not in 'x+' else col, mew=1.2, label=name if i == 0 else None)
        if j == 0:
            for i, k in enumerate(keys): ax.annotate(f'{m[k]:.2f}', (m[k], i + (j - 2.5) * 0.12), xytext=(0, -10), textcoords='offset points', ha='center', fontsize=7, color=TEXT)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(lbl); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('Value on the Alutaguse test AOI')
    ax.set_title('Test performance (bar = 95% block-bootstrap interval, frozen model only)', loc='left'); ax.grid(axis='y', visible=False)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_importance(res, path):
    g = res['train']['permutation_importance_groups']; gt = res['test']['permutation_importance_groups_post_hoc']; f = res['train']['permutation_importance_features']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1, 1.3]})
    names = list(g)
    for i, n in enumerate(names):
        a1.plot(g[n], [i - 0.12] * len(g[n]), '|', color=BLUE, ms=7, alpha=0.6); a1.plot(np.mean(g[n]), i - 0.12, 'o', color=BLUE, ms=8, mec='white', label='Pärnu CV (validation strips)' if i == 0 else None)
        a1.plot(gt[n], [i + 0.12] * len(gt[n]), '|', color=ORANGE, ms=7, alpha=0.6); a1.plot(np.mean(gt[n]), i + 0.12, 's', color=ORANGE, ms=7, mec='white', label='Alutaguse test (post hoc)' if i == 0 else None)
    a1.set_yticks(range(len(names))); a1.set_yticklabels(names); a1.axvline(0, color=TEXT2, lw=0.8); a1.set_xlabel('Drop in AP when group is permuted'); a1.set_title('Grouped permutation importance', loc='left'); a1.legend(loc='lower right', fontsize=7.5); a1.grid(axis='y', visible=False)
    top = sorted(f, key=lambda k: -np.mean(f[k]))[:15]
    a2.barh(range(len(top)), [np.mean(f[k]) for k in top], color=BLUE, height=0.6)
    for i, k in enumerate(top): a2.plot(f[k], [i] * len(f[k]), '|', color=TEXT, ms=6, alpha=0.6)
    a2.set_yticks(range(len(top))); a2.set_yticklabels(top, fontsize=8); a2.invert_yaxis(); a2.set_xlabel('Drop in AP (mean of 4 folds; ticks = folds)'); a2.set_title('Top 15 single features (Pärnu CV)', loc='left'); a2.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_shift(res, path):
    smd = res['test']['domain_shift_smd']; groups = res['train']['feature_groups']; grp = {n: g for g, ns in groups.items() for n in ns}
    keys = sorted(smd, key=lambda k: smd[k])
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(range(len(keys)), [np.clip(smd[k], -3, 3) for k in keys], color=[BLUE if abs(smd[k]) < 1 else ORANGE for k in keys], height=0.7)
    for i, k in enumerate(keys):
        if abs(smd[k]) > 3: ax.annotate(f'{smd[k]:.1f} (clipped)', (np.clip(smd[k], -3, 3), i), xytext=(-4 if smd[k] > 0 else 4, 0), textcoords='offset points', ha='right' if smd[k] > 0 else 'left', va='center', fontsize=7, color='white')
    ax.set_xlim(-3.2, 3.2)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([f'{k}  [{grp[k]}]' for k in keys], fontsize=7); ax.axvline(0, color=TEXT2, lw=0.8)
    for x in (-1, 1): ax.axvline(x, color=TEXT2, lw=0.6, ls=':')
    ax.set_xlabel('Standardised mean difference, test − train (train SD units)'); ax.set_title('Feature distribution shift between AOIs\n(orange: |SMD| ≥ 1)', loc='left'); ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_map(a, prob, det, y, ref, minor, title, path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    img = rgb(a); e = extent(a)
    axs[0].imshow(img, extent=e); draw_lines(axs[0], ref, color='white', lw=1.2, ls='--'); draw_lines(axs[0], minor, color='#ffbb22', lw=0.8, ls=':')
    axs[0].legend(handles=[Line2D([], [], color='white', ls='--', label='OSM power line ≥35 kV (weak reference)'), Line2D([], [], color='#ffbb22', ls=':', label='OSM minor line (ignored)')],
                  loc='lower left', fontsize=7, frameon=True, facecolor='#333333', labelcolor='white', framealpha=0.8)
    map_axes(axs[0], a, 'Sentinel-2 true colour, ' + a['manifest']['layers']['sentinel2']['acquisition_datetime'][:10])
    im = axs[1].imshow(np.ma.masked_invalid(prob), cmap='Blues', vmin=0, vmax=1, extent=e); fig.colorbar(im, ax=axs[1], fraction=0.035, label='P(corridor)')
    map_axes(axs[1], a, 'Model probability')
    axs[2].imshow(img, extent=e)
    rows, cols = np.mgrid[0:a['shape'][0], 0:a['shape'][1]]
    xs = (a['transform'].c + (cols + 0.5) * 10) / 1000; ys = (a['transform'].f - (rows + 0.5) * 10) / 1000
    axs[2].contour(xs, ys, (y == 1).astype(float), levels=[0.5], colors='white', linewidths=0.9, linestyles='--')
    axs[2].contour(xs, ys, det.astype(float), levels=[0.5], colors=ORANGE, linewidths=1.4)
    axs[2].legend(handles=[Line2D([], [], color=ORANGE, lw=1.6, label='Detected corridor contour'), Line2D([], [], color='white', ls='--', label='Reference corridor (±15 m of OSM line)')],
                  loc='lower left', fontsize=7, frameon=True, facecolor='#333333', labelcolor='white', framealpha=0.8)
    map_axes(axs[2], a, 'Detected ROI contours vs reference')
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold'); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result', required=True); p.add_argument('--test-run', required=True); p.add_argument('--test-s1', required=True)
    p.add_argument('--out'); args = p.parse_args()
    d = Path(args.result); out = Path(args.out or d / 'figures'); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((d / 'results.json').read_text()); arr = dict(np.load(d / 'arrays.npz')); pr = res['protocol']
    A = load_aoi(pr['train_run'], pr['train_s1']); B = load_aoi(args.test_run, args.test_s1)
    yA, _, refA, _ = labels(A, use_axis=pr['label_rule']['reference'].endswith('training AOI)')); yB, _, refB, _ = labels(B, use_axis=False)
    _, minA, _ = osm_reference(A); _, minB, _ = osm_reference(B)
    mA = shapely.union_all([m['geom'] for m in minA]) if minA else None; mB = shapely.union_all([m['geom'] for m in minB]) if minB else None
    fig_layers(A, yA, refA, 'Training AOI: Pärnu', out / 'layers_train_parnu.png'); fig_layers(B, yB, refB, 'Test AOI: Alutaguse', out / 'layers_test_alutaguse.png')
    fig_training(res, out / 'training_progress.png'); fig_cv(res, out / 'cv_feature_sets_models.png'); fig_tuning(res, out / 'hgb_tuning.png')
    fig_learning(res, out / 'learning_curve.png'); fig_importance(res, out / 'permutation_importance.png'); fig_shift(res, out / 'domain_shift.png')
    with rasterio.open(B['s1_path']) as s: vh_lc_B = -s.read(3)
    vh_lc_B = np.where(B['valid'], np.nan_to_num(vh_lc_B, nan=np.nanmin(vh_lc_B)), np.nanmin(vh_lc_B))
    fig_curves(arr, vh_lc_B, None, out / 'pr_roc_curves.png'); fig_test_metrics(res, out / 'test_metrics.png')
    fig_map(A, arr['oofA'], arr['detA'].astype(bool), yA, refA, mA, 'Training AOI (Pärnu): out-of-fold predictions from spatial CV', out / 'map_train_parnu.png')
    fig_map(B, arr['pB'], arr['detB'].astype(bool), yB, refB, mB, 'Test AOI (Alutaguse): frozen model, single assessment', out / 'map_test_alutaguse.png')
    print('\n'.join(sorted(str(p) for p in out.glob('*.png'))))


if __name__ == '__main__': main()
