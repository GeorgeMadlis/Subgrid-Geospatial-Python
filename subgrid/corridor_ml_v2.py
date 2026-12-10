"""Revision v2 of corridor detection, triggered by the v1 test result.

v1 test AOI (Alutaguse) becomes development data. Changes, all fixed before reading the
fresh test AOI:
  * label ignore band widened from 15-45 m to 15-100 m (observed clearings extend 50-100 m);
  * training on both development AOIs (Pärnu + Alutaguse);
  * iterations, threshold and an elongation filter chosen by leave-one-AOI-out transfer;
  * primary area precision counts detections within 100 m of the reference line.

  develop  fit, select and freeze the v2 protocol (reads only development AOIs)
  test     single assessment on the fresh test AOI with the frozen protocol
  figures  plots for develop/test outputs
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from scipy import ndimage
from shapely.geometry import box, mapping, shape
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve

from subgrid.corridor_data import TO_LL
from subgrid.corridor_ml import (FEATURE_SETS, POS_HALF_WIDTH, block_bootstrap, boot_fn, build_features, hgb, labels,
                                 line_metrics, load, load_aoi, now, pixel_metrics, remove_small, save, sha, transport)

ROOT = Path(__file__).resolve().parent.parent
IGNORE_V2 = 100.0
FEATURE_SET = 'S2+S1+context'                       # selected in v1 by spatial CV on Pärnu
HGB_CFG = dict(lr=0.1, leaves=31, min_leaf=100)     # selected in v1
ITER_GRID = (30, 60, 120, 240)
THRESHOLDS = np.round(np.arange(0.30, 0.96, 0.05), 2)
MIN_LENGTH = (0, 300, 600, 1000)
MAX_WIDTH = (100, 150, 250, np.inf)
MIN_PX = 10


def elongation_filter(det, min_length_m, max_width_m, res=10.0):
    """Keep 8-connected components whose principal-axis extent >= min_length_m and area/extent <= max_width_m."""
    if min_length_m <= 0 and not np.isfinite(max_width_m): return det, []
    lab, n = ndimage.label(det, structure=np.ones((3, 3))); keep = np.zeros(n + 1, bool); stats = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == i); xy = np.column_stack([cc, rr]).astype(float) * res
        if len(xy) < 3: continue
        _, vec = np.linalg.eigh(np.cov(xy.T)); proj = xy @ vec[:, -1]
        length = float(proj.max() - proj.min() + res); width = len(xy) * res * res / length
        keep[i] = length >= min_length_m and width <= max_width_m; stats.append({'length_m': length, 'width_m': width, 'kept': bool(keep[i])})
    return keep[lab], stats


def postprocess(prob, threshold, min_length, max_width):
    det = remove_small(np.nan_to_num(prob) >= threshold, MIN_PX)
    return elongation_filter(det, min_length, max_width)[0]


def ref_samples(a, reference, step=10.0):
    t = a['transform']; h, w = a['shape']; ref = reference.intersection(box(*a['manifest']['aoi_bounds']))
    pts = [l.interpolate(s) for l in (ref.geoms if hasattr(ref, 'geoms') else [ref]) if l.length > 0 for s in np.arange(step / 2, l.length, step)]
    rc = [(int((p.y - t.f) / t.e), int((p.x - t.c) / t.a)) for p in pts]
    return np.array([(r, c) for r, c in rc if 0 <= r < h and 0 <= c < w and a['valid'][r, c]])


def fast_objective(det, samples, dist):
    """Harmonic mean of line-length recall (15 m, pixel-centre approximation) and area precision within 100 m."""
    if not det.any(): return 0.0, 0.0, 0.0
    d = ndimage.distance_transform_edt(~det) * 10.0
    rec = float(np.mean(d[samples[:, 0], samples[:, 1]] <= POS_HALF_WIDTH)); prec = float(np.mean(dist[det] <= IGNORE_V2))
    return (2 * rec * prec / (rec + prec) if rec + prec else 0.0), rec, prec


def dev_aois(args):
    P = load_aoi(args.train_run, args.train_s1); A = load_aoi(args.dev_run, args.dev_s1)
    out = []
    for a, axis in [(P, not args.no_axis), (A, False)]:
        names, groups, X = build_features(a); y, d, ref, info = labels(a, use_axis=axis, ignore_to=IGNORE_V2)
        out.append({'a': a, 'X': X, 'y': y, 'd': d, 'ref': ref, 'info': info, 'samples': ref_samples(a, ref)})
    cols = [i for i, n in enumerate(names) if groups[n] in FEATURE_SETS[FEATURE_SET]]
    return out, names, cols


def develop(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    D, names, cols = dev_aois(args); tags = ['parnu', 'alutaguse']
    def xy(k): m = D[k]['y'] >= 0; return D[k]['X'][m][:, cols], D[k]['y'][m]
    # Leave-one-AOI-out staged curves (training progress) and iteration choice.
    curves, loao = {}, {}
    for k in (0, 1):
        Xt, yt = xy(1 - k); Xv, yv = xy(k)
        mdl = hgb(**HGB_CFG, iters=max(ITER_GRID)).fit(Xt, yt)
        sv = list(mdl.staged_predict_proba(Xv)); st = list(mdl.staged_predict_proba(Xt[::5]))
        key = f'{tags[1 - k]}->{tags[k]}'
        curves[key] = {'iters': list(range(1, len(sv) + 1, 5)),
                       'val_ap': [float(average_precision_score(yv == 1, sv[i][:, 1])) for i in range(0, len(sv), 5)],
                       'val_logloss': [float(log_loss(yv == 1, sv[i][:, 1], labels=[0, 1])) for i in range(0, len(sv), 5)],
                       'train_logloss': [float(log_loss(yt[::5] == 1, st[i][:, 1], labels=[0, 1])) for i in range(0, len(st), 5)]}
        loao[key] = {str(it): float(average_precision_score(yv == 1, sv[it - 1][:, 1])) for it in ITER_GRID}
        print('LOAO', key, loao[key], flush=True)
    n_iter = max(ITER_GRID, key=lambda it: np.mean([loao[k][str(it)] for k in loao]))
    # LOAO probability maps with the chosen iteration count.
    probs = []
    for k in (0, 1):
        Xt, yt = xy(1 - k); mdl = hgb(**HGB_CFG, iters=n_iter).fit(Xt, yt)
        p = mdl.predict_proba(D[k]['X'].reshape(-1, len(names))[:, cols])[:, 1].reshape(D[k]['a']['shape']); p[~D[k]['a']['valid']] = np.nan; probs.append(p)
    # Post-processing grid on LOAO predictions: objective averaged over both transfer directions.
    grid = []
    for th in THRESHOLDS:
        base = [remove_small(np.nan_to_num(p) >= th, MIN_PX) for p in probs]
        for L in MIN_LENGTH:
            for W in MAX_WIDTH:
                res = [fast_objective(elongation_filter(b, L, W)[0], D[k]['samples'], D[k]['d']) for k, b in enumerate(base)]
                grid.append({'threshold': float(th), 'min_length_m': L, 'max_width_m': None if not np.isfinite(W) else W,
                             'objective': float(np.mean([r[0] for r in res])), 'per_aoi': {tags[k]: {'hm': r[0], 'line_recall': r[1], 'area_precision_100m': r[2]} for k, r in enumerate(res)}})
    for g_ in grid: g_['objective_min'] = float(min(v['hm'] for v in g_['per_aoi'].values()))
    best_mean = max(grid, key=lambda g: g['objective']); best_min = max(grid, key=lambda g: g['objective_min'])
    best, secondary = (best_min, best_mean) if args.objective == 'min' else (best_mean, best_min)
    no_shape = max([g for g in grid if g['min_length_m'] == 0 and g['max_width_m'] is None], key=lambda g: g['objective'])
    W = best['max_width_m'] if best['max_width_m'] is not None else np.inf
    dev_eval = {}
    for k in (0, 1):
        det = postprocess(probs[k], best['threshold'], best['min_length_m'], W)
        dev_eval[f'{tags[1 - k]}->{tags[k]}'] = pixel_metrics(D[k]['y'], np.nan_to_num(probs[k]), det) | line_metrics(D[k]['a'], D[k]['ref'], det, D[k]['d'], zones=(45.0, IGNORE_V2))
    # Baseline threshold (S1 VH local contrast, negated) chosen on pooled development pixels.
    s = np.concatenate([-D[k]['X'][..., names.index('VH_localcontrast_s20')][D[k]['y'] >= 0] for k in (0, 1)])
    yy = np.concatenate([D[k]['y'][D[k]['y'] >= 0] == 1 for k in (0, 1)]); pr, rc, th = precision_recall_curve(yy, s)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12); base_th = float(th[int(np.nanargmax(f1[:-1]))])
    # Post hoc sensitivity of the v1 test result to the widened ignore band (descriptive only).
    v1 = {}
    if Path(args.v1).exists():
        arr = np.load(Path(args.v1) / 'arrays.npz'); a = D[1]
        v1 = pixel_metrics(a['y'], np.nan_to_num(arr['pB']), arr['detB'].astype(bool)) | line_metrics(a['a'], a['ref'], arr['detB'].astype(bool), a['d'], zones=(45.0, IGNORE_V2))
    # Freeze: final model on both development AOIs.
    Xall = np.concatenate([xy(0)[0], xy(1)[0]]); yall = np.concatenate([xy(0)[1], xy(1)[1]])
    final = hgb(**HGB_CFG, iters=n_iter).fit(Xall, yall)
    protocol = {'version': 'v2', 'frozen_utc': now(), 'trigger': 'v1 test AOI result (label band narrower than clearings; compact clear-cuts detected)',
                'development_runs': [str(D[0]['a']['run']), str(D[1]['a']['run'])], 'development_s1': [D[0]['a']['s1_path'], D[1]['a']['s1_path']],
                'feature_set': FEATURE_SET, 'features': [names[c] for c in cols], 'model': 'HistGradientBoostingClassifier',
                'hyperparameters': HGB_CFG | {'max_iter': n_iter, 'l2_regularization': 1.0, 'class_weight': 'balanced'},
                'threshold': best['threshold'], 'min_component_px': MIN_PX, 'elongation_filter': {'min_length_m': best['min_length_m'], 'max_width_m': best['max_width_m']},
                'selection_objective': f'{args.objective} over the two leave-one-AOI-out directions of the harmonic mean of line-length recall (15 m) and area precision within 100 m',
                'selection_history': 'The mean objective was run first and selected threshold %.2f, min length %s m, max width %s m, which gave no detections in Pärnu (worst-case 0). Replaced by the worst-case (min) objective before any test AOI data were read.' % (best_mean['threshold'], best_mean['min_length_m'], best_mean['max_width_m']),
                'secondary_variant': {'name': 'v2 secondary: mean-objective elongation filter', 'threshold': secondary['threshold'], 'min_length_m': secondary['min_length_m'], 'max_width_m': secondary['max_width_m']},
                'label_rule': {'positive_half_width_m': POS_HALF_WIDTH, 'ignore_to_m': IGNORE_V2, 'reference': 'OSM power=line >=35 kV; provisional axis added in Pärnu only'},
                'primary_test_metrics': ['line_length_recall (15 m)', 'area_precision_within_100m', 'average_precision', 'f1'],
                'also_reported': ['v2 secondary: mean-objective elongation filter (see secondary_variant)', 'v1 frozen model', 'S1 VH contrast baseline (threshold %.4f)' % base_th, 'Random (M0)'],
                'baseline_threshold': base_th, 'train_input_hashes': {f'{t}:{p.name}': sha(p) for t, d in zip(tags, D) for p in [d['a']['run'] / 's2.tif', d['a']['run'] / 'osm' / 'overpass_power.json', Path(d['a']['s1_path'])]}}
    save(out / 'protocol_v2_frozen.json', protocol)
    save(out / 'develop.json', {'command': 'python -m subgrid.corridor_ml_v2 ' + ' '.join(sys.argv[1:]), 'runtime_s': round(time.time() - t0, 1),
                                'python_source_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                                'labels': {t: d['info'] for t, d in zip(tags, D)}, 'loao_ap_by_iterations': loao, 'curves': curves, 'n_iter': n_iter,
                                'postprocessing_grid': grid, 'selected': best, 'secondary': secondary, 'objective': args.objective, 'best_without_shape_filter': no_shape, 'dev_eval_loao': dev_eval,
                                'v1_alutaguse_with_ignore100_post_hoc': v1})
    np.savez_compressed(out / 'arrays_dev.npz', p_parnu=probs[0], p_alutaguse=probs[1], y_parnu=D[0]['y'], y_alutaguse=D[1]['y'])
    print('FROZEN v2', protocol['hyperparameters'], protocol['threshold'], protocol['elongation_filter'], json.dumps(dev_eval, default=float)[:600])


def test(args):
    out = Path(args.out); pr = load(out / 'protocol_v2_frozen.json'); t0 = time.time()
    D, names, cols = dev_aois(args)
    assert pr['features'] == [names[c] for c in cols]
    xy = lambda k: (D[k]['X'][D[k]['y'] >= 0][:, cols], D[k]['y'][D[k]['y'] >= 0])
    final = hgb(**HGB_CFG, iters=pr['hyperparameters']['max_iter']).fit(np.concatenate([xy(0)[0], xy(1)[0]]), np.concatenate([xy(0)[1], xy(1)[1]]))
    # v1 frozen model, refitted deterministically from its protocol.
    v1p = load(Path(args.v1) / 'protocol_frozen.json'); P = D[0]
    y1, _, _, _ = labels(P['a'], use_axis=True); hp = v1p['hyperparameters']
    v1cols = [names.index(n) for n in v1p['features']]
    v1m = hgb(lr=hp['lr'], leaves=hp['leaves'], min_leaf=hp['min_leaf'], iters=hp['max_iter']).fit(P['X'][y1 >= 0][:, v1cols], y1[y1 >= 0])
    # ---- fresh test AOI ----
    T = load_aoi(args.test_run, args.test_s1); _, _, XT = build_features(T)
    yT, dT, refT, infoT = labels(T, use_axis=False, ignore_to=IGNORE_V2); trT = transport(T)
    flat = XT.reshape(-1, len(names)); W = pr['elongation_filter']['max_width_m'] or np.inf
    p2 = final.predict_proba(flat[:, cols])[:, 1].reshape(T['shape']); p2[~T['valid']] = np.nan
    p1 = v1m.predict_proba(flat[:, v1cols])[:, 1].reshape(T['shape']); p1[~T['valid']] = np.nan
    sb = -XT[..., names.index('VH_localcontrast_s20')]; sb = np.where(T['valid'], np.nan_to_num(sb, nan=np.nanmin(sb)), np.nanmin(sb))
    rnd = np.random.default_rng(42).random(T['shape'])
    dets = {'v2 HGB (frozen primary)': (p2, postprocess(p2, pr['threshold'], pr['elongation_filter']['min_length_m'], W)),
            'v2 secondary: mean-objective elongation filter': (p2, postprocess(p2, pr['secondary_variant']['threshold'], pr['secondary_variant']['min_length_m'], pr['secondary_variant']['max_width_m'] or np.inf)),
            'v1 frozen model (Pärnu only)': (p1, remove_small(np.nan_to_num(p1) >= v1p['threshold'], v1p['min_component_px'])),
            'S1 VH contrast baseline': (sb, remove_small(sb >= pr['baseline_threshold'], MIN_PX)),
            'Random (M0)': (rnd, remove_small(rnd >= np.quantile(rnd, 0.95), MIN_PX))}
    res = {}
    for name, (s, det) in dets.items():
        m = pixel_metrics(yT, np.nan_to_num(s), det) | line_metrics(T, refT, det, dT, transport_geom=trT, zones=(45.0, IGNORE_V2))
        for tol in (30.0, 45.0): m[f'line_length_recall_tol{int(tol)}'] = line_metrics(T, refT, det, dT, tol=tol)['line_length_recall']
        res[name] = m
    prim = 'v2 HGB (frozen primary)'
    res[prim]['bootstrap_95ci'], nb = block_bootstrap(yT, np.nan_to_num(p2), dets[prim][1], T['shape'], boot_fn)
    save(out / 'test.json', {'command': 'python -m subgrid.corridor_ml_v2 ' + ' '.join(sys.argv[1:]), 'assessed_utc': now(), 'runtime_s': round(time.time() - t0, 1),
                             'protocol_sha256': sha(out / 'protocol_v2_frozen.json'), 'test_run': str(T['run']), 'test_s1': T['s1_path'],
                             'labels': infoT, 'results': res, 'bootstrap_resamples': nb})
    np.savez_compressed(out / 'arrays_test.npz', p2=p2, p1=p1, y=yT, det2=dets[prim][1], det2_secondary=dets['v2 secondary: mean-objective elongation filter'][1], det1=dets['v1 frozen model (Pärnu only)'][1], sb=sb)
    prof = dict(driver='GTiff', height=T['shape'][0], width=T['shape'][1], count=1, crs='EPSG:3301', transform=T['transform'], compress='deflate')
    with rasterio.open(out / 'test_torva_probability_v2.tif', 'w', dtype='float32', nodata=np.nan, **prof) as dst: dst.write(p2.astype('float32'), 1)
    det = dets[prim][1]
    feats = [{'type': 'Feature', 'geometry': mapping(shapely.transform(shape(g), lambda c: np.column_stack(TO_LL(c[:, 0], c[:, 1])))), 'properties': {'class': 'detected corridor (v2)'}}
             for g, v in rasterio.features.shapes(det.astype('uint8'), mask=det, transform=T['transform']) if v == 1]
    save(out / 'test_torva_detections_v2.geojson', {'type': 'FeatureCollection', 'features': feats, 'note': 'Contours of thresholded, elongation-filtered model probability; not verified corridor boundaries.'})
    print(json.dumps({k: {m: v[m] for m in ['average_precision', 'f1', 'precision', 'recall', 'line_length_recall', 'area_precision_within_100m']} for k, v in res.items()}, indent=1))


def figures(args):
    from subgrid import corridor_figures as F
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out = Path(args.out); fig = Path(args.fig_out or out / 'figures'); fig.mkdir(parents=True, exist_ok=True)
    dev = load(out / 'develop.json'); tst = load(out / 'test.json'); pr = load(out / 'protocol_v2_frozen.json')
    ad = dict(np.load(out / 'arrays_dev.npz')); at = dict(np.load(out / 'arrays_test.npz'))
    D, names, cols = dev_aois(args); T = load_aoi(args.test_run, args.test_s1); yT, dT, refT, _ = labels(T, use_axis=False, ignore_to=IGNORE_V2)
    # Training progress, leave-one-AOI-out.
    f, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for (key, c), col in zip(dev['curves'].items(), [F.BLUE, F.ORANGE]):
        a1.plot(c['iters'], c['train_logloss'], color=col, lw=1.4, ls='--'); a1.plot(c['iters'], c['val_logloss'], color=col, lw=2, label=f'train {key.split("->")[0]} → validate {key.split("->")[1]}')
        a2.plot(c['iters'], c['val_ap'], color=col, lw=2, label=f'train {key.split("->")[0]} → validate {key.split("->")[1]}')
    for ax in (a1, a2): ax.axvline(dev['n_iter'], color=F.TEXT2, lw=1, ls=':'); ax.set_xlabel('Boosting iterations')
    a1.set_ylabel('Log-loss (solid = held-out AOI, dashed = training AOI)'); a1.set_title('v2 training progress: loss', loc='left'); a1.legend(fontsize=7.5)
    a2.set_ylabel('Average precision on held-out AOI'); a2.set_title(f'v2 transfer AP (selected {dev["n_iter"]} iterations)', loc='left'); a2.legend(fontsize=7.5)
    f.tight_layout(); f.savefig(fig / 'v2_training_progress.png'); plt.close(f)
    # Post-processing selection heatmap: best objective over thresholds for each (length, width).
    g = dev['postprocessing_grid']; Ls = list(MIN_LENGTH); Ws = [None if not np.isfinite(w) else w for w in MAX_WIDTH]
    M = np.array([[max(x['objective_min'] for x in g if x['min_length_m'] == L and x['max_width_m'] == W) for W in Ws] for L in Ls])
    f, ax = plt.subplots(figsize=(5.8, 3.8)); im = ax.imshow(M, cmap='Blues', vmin=M.min() - 0.05, vmax=M.max())
    for i in range(len(Ls)):
        for j in range(len(Ws)): ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='white' if M[i, j] > (M.min() + M.max()) / 2 else F.TEXT, fontsize=9)
    ax.set_xticks(range(len(Ws))); ax.set_xticklabels([f'≤{int(w)} m' if w else 'no limit' for w in Ws]); ax.set_yticks(range(len(Ls))); ax.set_yticklabels([f'≥{L} m' if L else 'none' for L in Ls])
    ax.set_xlabel('Maximum mean component width'); ax.set_ylabel('Minimum component length'); ax.grid(False)
    ax.set_title('Elongation filter selection (LOAO; best\nthreshold per cell; worst AOI of the harmonic\nmean of line recall and area precision ≤100 m)', loc='left'); f.colorbar(im, ax=ax, fraction=0.04)
    f.tight_layout(); f.savefig(fig / 'v2_postprocessing_selection.png'); plt.close(f)
    # Maps.
    W = pr['elongation_filter']['max_width_m'] or np.inf
    for k, tag, key in [(0, 'parnu', 'p_parnu'), (1, 'alutaguse', 'p_alutaguse')]:
        det = postprocess(ad[key], pr['threshold'], pr['elongation_filter']['min_length_m'], W)
        F.fig_map(D[k]['a'], ad[key], det, D[k]['y'], D[k]['ref'], None, f'v2 development ({tag}): predicted by the model trained on the other AOI (primary post-processing)', fig / f'v2_map_dev_{tag}.png')
        sv = pr['secondary_variant']; det = postprocess(ad[key], sv['threshold'], sv['min_length_m'], sv['max_width_m'] or np.inf)
        F.fig_map(D[k]['a'], ad[key], det, D[k]['y'], D[k]['ref'], None, f'v2 development ({tag}): other-AOI model, secondary elongation filter', fig / f'v2_map_dev_{tag}_secondary.png')
    F.fig_map(T, at['p2'], at['det2'].astype(bool), yT, refT, None, 'Fresh test AOI (Tõrva–Abja 110 kV): frozen v2 primary, single assessment', fig / 'v2_map_test_torva.png')
    F.fig_map(T, at['p2'], at['det2_secondary'].astype(bool), yT, refT, None, 'Fresh test AOI (Tõrva–Abja 110 kV): frozen v2 secondary (elongation filter)', fig / 'v2_map_test_torva_secondary.png')
    F.fig_layers(T, yT, refT, 'Fresh test AOI: Tõrva', fig / 'layers_test2_torva.png')
    # PR curves and metric comparison on the fresh test AOI.
    lb = yT >= 0
    from sklearn.metrics import roc_curve, roc_auc_score
    f, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, s, col, ls in [('v2 HGB (frozen)', np.nan_to_num(at['p2']), F.BLUE, '-'), ('v1 frozen model', np.nan_to_num(at['p1']), F.ORANGE, '-'), ('S1 VH contrast baseline', at['sb'], F.GREY, '--')]:
        p, r, _ = precision_recall_curve(yT[lb] == 1, s[lb]); fp, tp, _ = roc_curve(yT[lb] == 1, s[lb])
        a1.plot(r, p, color=col, ls=ls, lw=2, label=f'{name} (AP {average_precision_score(yT[lb] == 1, s[lb]):.2f})'); a2.plot(fp, tp, color=col, ls=ls, lw=2, label=f'{name} (AUC {roc_auc_score(yT[lb] == 1, s[lb]):.2f})')
    a1.axhline((yT[lb] == 1).mean(), color=F.TEXT2, lw=0.8, ls=':'); a2.plot([0, 1], [0, 1], color=F.GRID)
    a1.set_xlabel('Recall'); a1.set_ylabel('Precision'); a1.set_title('Tõrva test: precision–recall (dotted = prevalence)', loc='left'); a1.legend(fontsize=7.5)
    a2.set_xlabel('False-positive rate'); a2.set_ylabel('True-positive rate'); a2.set_title('Tõrva test: ROC', loc='left'); a2.legend(fontsize=7.5, loc='lower right')
    f.tight_layout(); f.savefig(fig / 'v2_pr_roc_test.png'); plt.close(f)
    keys = ['line_length_recall', 'area_precision_within_100m', 'area_precision_within_45m', 'average_precision', 'f1', 'precision', 'recall', 'iou']
    lbl = ['Line-length recall (15 m)', 'Detected area ≤100 m of line', 'Detected area ≤45 m of line', 'AP (pixel)', 'F1 (pixel)', 'Precision (pixel)', 'Recall (pixel)', 'IoU (pixel)']
    R = tst['results']; ci = R['v2 HGB (frozen primary)']['bootstrap_95ci']
    series = [('v2 HGB (frozen primary)', F.BLUE, 'o'), ('v2 secondary: mean-objective elongation filter', F.AQUA, 'D'), ('v1 frozen model (Pärnu only)', F.ORANGE, 's'),
              ('S1 VH contrast baseline', F.GREY, 'x'), ('Random (M0)', F.GREY, '+')]
    f, ax = plt.subplots(figsize=(9.5, 4.8))
    for j, (name, col, mk) in enumerate(series):
        m = R[name]
        for i, k in enumerate(keys):
            yy = i + (j - 2) * 0.14
            if m.get(k) is None: continue
            if j == 0 and k in ci: ax.plot(ci[k], [yy, yy], color=F.BLUE, lw=2, alpha=0.5)
            ax.plot(m[k], yy, mk, color=col, ms=7 if mk not in 'x+' else 8, mec='white' if mk not in 'x+' else col, mew=1.2, label=name if i == 0 else None)
            if j == 0: ax.annotate(f'{m[k]:.2f}', (m[k], yy), xytext=(0, -10), textcoords='offset points', ha='center', fontsize=7, color=F.TEXT)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(lbl); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('Value on the Tõrva test AOI')
    ax.set_title('Fresh test performance (bar = 95% block-bootstrap interval, primary only)', loc='left'); ax.grid(axis='y', visible=False); ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7.5)
    f.tight_layout(); f.savefig(fig / 'v2_test_metrics.png'); plt.close(f)
    print('\n'.join(sorted(str(p) for p in fig.glob('v2_*.png'))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['develop', 'test', 'figures'])
    p.add_argument('--train-run', required=True); p.add_argument('--train-s1', required=True)
    p.add_argument('--dev-run', required=True); p.add_argument('--dev-s1', required=True)
    p.add_argument('--test-run'); p.add_argument('--test-s1'); p.add_argument('--v1', default='runs/corridor-ml-20261208')
    p.add_argument('--out', required=True); p.add_argument('--fig-out'); p.add_argument('--no-axis', action='store_true')
    p.add_argument('--objective', choices=['min', 'mean'], default='min')
    args = p.parse_args(); {'develop': develop, 'test': test, 'figures': figures}[args.action](args)


if __name__ == '__main__': main()
