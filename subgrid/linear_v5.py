"""v5 experiments on the 29 development AOIs (and, once frozen, the fresh test AOIs).

Builds on v4 (same labels, folds, line extraction and metrics) and adds:
  1. Stage B on U-Net candidates, with U-Net and gradient-boosting power probabilities as features;
  2. U-Net variants (multi-task heads, strip-feature channels, edge hard negatives, seeds), trained by
     ``linear_v5_unet.py`` and evaluated here;
  3. one-sided edge diagnostics and edge-versus-strip features;
  4. ridge non-maximum-suppression centrelines as an alternative to skeletons;
  5. a power-specific Stage B on the union of LAS and power-model candidates, with straight-run features.

  python -m subgrid.linear_v5 run --jobs 4
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import shapely
from joblib import Parallel, delayed
from scipy import ndimage
from shapely.geometry import mapping
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

from subgrid.corridor_data import commit, load, now, save
from subgrid.linear_v4 import (EPS_SWEEP, RES, SEG_CLASSES, STAGE_B_EPS, aoi_bootstrap, extract_lines, line_eval,
                               load_items, pixel_scores, ref_samples, sample_class, sample_raster, segment_features,
                               segment_truth)
from subgrid.linear_v4_data import ROOT

V4 = ROOT / 'runs' / 'linear-v4'
OUT = ROOT / 'runs' / 'linear-v5'
DEV_COHORT = ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'
EDGE_DIAG_M = 20.0
PROFILE_LAYERS = ('NDVI', 'NDMI', 'B11', 'B08', 'myNDVI_med')


# ---------- 4. ridge non-maximum suppression ----------

def ridge_nms_mask(p, valid, low=0.4, high=0.6, sigma=1.0):
    """Thin centreline mask: pixels that are local maxima of smoothed p across the ridge direction.

    The across-ridge direction is the eigenvector of the Hessian of p with the most negative
    eigenvalue. Ridge pixels with p >= low are kept when their 8-connected component (after a
    3 x 3 closing that bridges diagonal breaks) contains a pixel with p >= high.
    """
    p0 = np.nan_to_num(p)
    ps = ndimage.gaussian_filter(p0, sigma)
    a = ndimage.gaussian_filter(p0, sigma, order=(2, 0))
    c = ndimage.gaussian_filter(p0, sigma, order=(0, 2))
    b = ndimage.gaussian_filter(p0, sigma, order=(1, 1))
    lam = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b ** 2)
    nr, nc = b, lam - a                      # eigenvector (row, col) for lam
    bad = (np.abs(nr) + np.abs(nc)) < 1e-12
    nr = np.where(bad, 1.0, nr)
    nc = np.where(bad, 0.0, nc)
    n = np.hypot(nr, nc)
    nr, nc = nr / n, nc / n
    rr, cc = np.mgrid[0:p0.shape[0], 0:p0.shape[1]].astype('float32')
    fwd = ndimage.map_coordinates(ps, [rr + nr, cc + nc], order=1, mode='nearest')
    bwd = ndimage.map_coordinates(ps, [rr - nr, cc - nc], order=1, mode='nearest')
    ridge = (ps >= fwd) & (ps >= bwd) & (lam < 0) & (p0 >= low) & valid
    ridge = ndimage.binary_closing(ridge, np.ones((3, 3), bool)) & (p0 >= low) & valid
    lab, nlab = ndimage.label(ridge, np.ones((3, 3)))
    if nlab == 0:
        return ridge
    keep = np.zeros(nlab + 1, bool)
    keep[np.unique(lab[(p0 >= high) & ridge])] = True
    keep[0] = False
    return skeletonize(keep[lab])


def extract_nms(p, valid, t, low=0.4, high=0.6, **kw):
    p0 = np.nan_to_num(p)
    region = apply_hysteresis_threshold(p0, low, high) & valid
    return extract_lines(p, valid, t, low, high, mask=ridge_nms_mask(p, valid, low, high) & region,
                         width_mask=region, **kw)


# ---------- 3. edge diagnostics ----------

def load_edges(items):
    for it in items:
        z = np.load(OUT / 'edges' / f"{it['aid']}.npz")
        it['edge'] = z['edge']
        it['d_edge'] = z['d_edge'].astype('float32')
        it['d_tree'] = z['d_tree'].astype('float32')


def edge_diag(items, segs_per_aoi):
    """Where does unmatched ("false") detected length lie relative to mapped land-cover edges?"""
    n_false = n_edge = n_tree = 0
    base_n = base_edge = base_tree = 0
    for it, segs in zip(items, segs_per_aoi):
        neg = (it['yL'] == 0) & it['valid']
        base_n += int(neg.sum())
        base_edge += int((neg & (it['d_edge'] <= EDGE_DIAG_M)).sum())
        base_tree += int((neg & (it['d_tree'] <= EDGE_DIAG_M) & (it['d_edge'] > EDGE_DIAG_M)).sum())
        xy = [shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
              for s in segs if s['geom'].length >= RES]
        if not xy:
            continue
        xy = np.vstack(xy)
        lab, inside = sample_class(it, xy)
        f = inside & (lab == 0)
        de = sample_raster(it['d_edge'], xy, it['transform'])
        dt = sample_raster(it['d_tree'], xy, it['transform'])
        n_false += int(f.sum())
        n_edge += int((f & (de <= EDGE_DIAG_M)).sum())
        n_tree += int((f & (dt <= EDGE_DIAG_M) & (de > EDGE_DIAG_M)).sum())
    fe, ft = n_edge / max(n_false, 1), n_tree / max(n_false, 1)
    be, bt = base_edge / max(base_n, 1), base_tree / max(base_n, 1)
    return {'false_km': round(n_false * RES / 1000, 1), 'false_on_landcover_edge_frac': fe,
            'false_on_treeline_frac': ft, 'baseline_negative_area_on_edge_frac': be,
            'baseline_negative_area_on_treeline_frac': bt, 'edge_enrichment': fe / be if be else None,
            'treeline_enrichment': ft / bt if bt else None}


# ---------- 1/3/5. Stage B features ----------

def _profiles(ln, it, hw, off=20.0):
    L = ln.length
    s = np.arange(RES / 2, L, RES) if L > RES else np.array([L / 2])
    pts = shapely.line_interpolate_point(ln, s)
    pa = shapely.line_interpolate_point(ln, np.clip(s - 5, 0, L))
    pb = shapely.line_interpolate_point(ln, np.clip(s + 5, 0, L))
    xy = shapely.get_coordinates(pts)
    d = shapely.get_coordinates(pb) - shapely.get_coordinates(pa)
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    nrm[nrm == 0] = 1
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / nrm
    return xy, xy + normal * (hw + off), xy - normal * (hw + off)


def strip_edge_features(seg, it, maps):
    """Two-sided strip contrast versus one-sided edge contrast across the line, per layer and per map.

    For centre value c and flank values l, r (half-width + 20 m either side):
      strip2 = max(min(c - l, c - r), min(l - c, r - c))  (> 0 only if the centre differs from BOTH flanks
                                                          in the same direction)
      edge1  = |l - r| / (|c - l| + |c - r| + eps)        (near 1 for a step edge, near 0 for a symmetric strip)
    """
    ln = seg['geom']
    hw = max((seg.get('width_m') or 20.0) / 2, 5.0)
    xy, xl, xr = _profiles(ln, it, hw)
    t = it['transform']
    f = {}
    arrs = {k: it['layers'][k] for k in PROFILE_LAYERS} | maps
    for name, arr in arrs.items():
        c, l_, r_ = (sample_raster(arr, q, t) for q in (xy, xl, xr))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            s2 = np.maximum(np.minimum(c - l_, c - r_), np.minimum(l_ - c, r_ - c))
            e1 = np.abs(l_ - r_) / (np.abs(c - l_) + np.abs(c - r_) + 1e-6)
            f[f'{name}_strip2_mean'] = float(np.nanmean(s2))
            f[f'{name}_strip2_q25'] = float(np.nanquantile(s2, 0.25)) if np.isfinite(s2).any() else np.nan
            f[f'{name}_edge1_mean'] = float(np.nanmean(np.clip(e1, 0, 5)))
    return f


def straight_run_features(seg, tol=25.0, angle_deg=8.0):
    """Runs between angle points of the line simplified at ``tol`` metres.

    Overhead lines are straight between angle towers, so their runs are long and their angle points
    few and sharp; roads and tracks bend gradually.
    """
    g = seg['geom'].simplify(tol)
    co = np.asarray(g.coords)
    v = np.diff(co, axis=0)
    seglen = np.linalg.norm(v, axis=1)
    if len(seglen) == 0 or seglen.sum() == 0:
        return {'run_max_m': 0.0, 'run_median_m': 0.0, 'run_frac_ge300': 0.0, 'angle_pts_per_km': 0.0,
                'angle_mean_deg': 0.0}
    ang = np.arctan2(v[:, 1], v[:, 0])
    turn = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(ang))))) if len(ang) > 1 else np.zeros(0)
    runs, cur, apts = [], seglen[0], []
    for j, tr in enumerate(turn):
        if tr > angle_deg:
            runs.append(cur)
            apts.append(tr)
            cur = seglen[j + 1]
        else:
            cur += seglen[j + 1]
    runs.append(cur)
    runs = np.array(runs)
    L = seglen.sum()
    return {'run_max_m': float(runs.max()), 'run_median_m': float(np.median(runs)),
            'run_frac_ge300': float(runs[runs >= 300].sum() / L), 'angle_pts_per_km': len(apts) / max(L / 1000, 1e-3),
            'angle_mean_deg': float(np.mean(apts)) if apts else 0.0}


def segment_table(items, segs_per_aoi, p_las, extra_probs, extended=True):
    """Feature matrix and truth rows for Stage B."""
    rows, feats = [], []
    for i, (it, segs) in enumerate(zip(items, segs_per_aoi)):
        extra = {k: v[i] for k, v in extra_probs.items()}
        for j, sg in enumerate(segs):
            if sg['geom'].length < 2 * RES:
                continue
            f = segment_features(sg, it, p_las[i], extra)
            if extended:
                f |= strip_edge_features(sg, it, {k: np.nan_to_num(v) for k, v in extra.items()} | {'pLAS': np.nan_to_num(p_las[i])})
                f |= straight_run_features(sg)
            y, purity = segment_truth(sg, it) if 'yL' in it else ('none', 0.0)
            rows.append({'aid': it['aid'], 'fold': it.get('fold', -1), 'idx': j, 'y': y, 'purity': purity,
                         'length_m': sg['geom'].length, 'src': sg.get('src', 'las')})
            feats.append(f)
    names = list(feats[0])
    X = np.array([[f.get(n, np.nan) for n in names] for f in feats], float)
    return names, X, rows


def stage_b_clf():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                          l2_regularization=1.0, max_iter=200, class_weight='balanced', random_state=0)


def stage_b_v5(items, segs_per_aoi, p_las, extra_probs, edge_maps=None, extended=True):
    """Multiclass segment classifier with grouped CV (same folds as the pixel models)."""
    names, X, rows = segment_table(items, segs_per_aoi, p_las, extra_probs, extended)
    y = np.array([r['y'] for r in rows])
    fold = np.array([r['fold'] for r in rows])
    proba = np.zeros((len(y), len(SEG_CLASSES)))
    pred = np.empty(len(y), dtype=object)
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        clf = stage_b_clf().fit(X[tr], y[tr])
        pr = clf.predict_proba(X[te])
        for ci, cname in enumerate(clf.classes_):
            proba[te, SEG_CLASSES.index(cname)] = pr[:, ci]
        pred[te] = clf.classes_[pr.argmax(1)]
    lengths = np.array([r['length_m'] for r in rows])
    labels_ = [c for c in SEG_CLASSES if c in set(y) | set(pred)]
    cm_len = np.zeros((len(labels_), len(labels_)))
    for a_, b_, L in zip(y, pred, lengths):
        cm_len[labels_.index(a_), labels_.index(b_)] += L / 1000
    per_class = {}
    for c in labels_:
        tp = lengths[(y == c) & (pred == c)].sum()
        fp = lengths[(y != c) & (pred == c)].sum()
        fn = lengths[(y == c) & (pred != c)].sum()
        per_class[c] = {'precision_len': tp / (tp + fp) if tp + fp else None, 'recall_len': tp / (tp + fn) if tp + fn else None,
                        'support_km': round(lengths[y == c].sum() / 1000, 2)}
    for r, pp, pv in zip(rows, pred, proba):
        r['pred'] = str(pp)
        r['p_power'] = float(pv[SEG_CLASSES.index('power')])
        r['p_none'] = float(pv[SEG_CLASSES.index('none')])
    return {'n_features': len(names), 'labels': labels_, 'confusion_km': np.round(cm_len, 2).tolist(),
            'confusion_count': confusion_matrix(y, pred, labels=labels_).tolist(), 'per_class': per_class,
            'accuracy_len': float(lengths[y == pred].sum() / lengths.sum()), 'km': round(lengths.sum() / 1000, 1)}, rows


def dedupe_union(base, extra, it, tol=20.0, frac=0.7):
    """Add ``extra`` lines that are not already covered (>= frac of length within tol) by ``base``."""
    from subgrid.linear_v4 import rasterise_lines
    if not base:
        return list(base) + [dict(s, src='power') for s in extra]
    det = rasterise_lines([s['geom'] for s in base], it)
    D = ndimage.distance_transform_edt(~det) * RES
    out = [dict(s, src='las') for s in base]
    for s in extra:
        xy = shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
        d = sample_raster(D, xy, it['transform'])
        if not len(d) or np.nanmean(np.nan_to_num(d, nan=1e9) <= tol) < frac:
            out.append(dict(s, src='power'))
    return out


# ---------- experiment ----------

def json_nfa(v):
    """log10 NFA for GeoJSON: very long lines can underflow the binomial tail to -inf; write -1000 instead."""
    if v is None:
        return None
    return float(v) if np.isfinite(v) else -1000.0



def load_v5_probs(items):
    """All v5 U-Net OOF maps, keyed by file stem (e.g. UNET_LP_s0_L)."""
    out = {}
    for f in sorted((OUT / 'oof').glob('*.npz')):
        z = np.load(f)
        if all(it['aid'] in z.files for it in items):
            out[f.stem] = [z[it['aid']] for it in items]
    return out


def run(args):
    t0 = time.time()
    items = load_items(DEV_COHORT)
    load_edges(items)
    refs = [ref_samples(it) for it in items]
    probs = {}
    for name in ('P_v4', 'L_v4', 'UNET_L', 'UNET_P'):
        z = np.load(V4 / 'oof' / f'{name}.npz')
        probs[name] = [z[it['aid']] for it in items]
    probs |= load_v5_probs(items)
    res = {'pixel': {}, 'lines': {}, 'edge_diag': {}, 'stage_b': {}, 'seeds': {}}
    segs = {}
    T = lambda it: it['transform']

    for name, pr in probs.items():
        res['pixel'][name] = {'AP_LAS': pixel_scores(items, pr, 'yL')['ap_pooled'],
                              'AP_power': pixel_scores(items, pr, 'yP')['ap_pooled']}
        print(f"  pixel {name}: AP LAS {res['pixel'][name]['AP_LAS']:.3f} power {res['pixel'][name]['AP_power']:.3f}", flush=True)

    def evaluate(tag, out, sweep=True):
        segs[tag + '@all'] = out
        for eps in (EPS_SWEEP if sweep else (0.0,)):
            sub = [[s for s in o if s['nfa_log10'] < eps] for o in out]
            key = tag if eps == 0.0 else f'{tag}@eps{eps:g}'
            res['lines'][key] = line_eval(items, sub, refs)
            if eps == 0.0:
                segs[tag] = sub
        r = res['lines'][tag]
        print(f"  {tag}: C {r['completeness_all_pos']:.3f} K {r['correctness_pos']:.3f} | power C "
              f"{r['completeness_power']:.3f} K {r['correctness_power']:.3f} | {r['detected_km']} km", flush=True)

    def lines(tag, fn, sweep=True):
        print(f'[{now()}] lines {tag}', flush=True)
        evaluate(tag, Parallel(n_jobs=args.jobs, prefer='threads')(delayed(fn)(it, i) for i, it in enumerate(items)), sweep)

    # Baselines from v4 and the centreline comparison (step 4)
    for name in ('L_v4', 'UNET_L'):
        lines(f'{name}_nfa', lambda it, i, n=name: extract_lines(probs[n][i], it['valid'], T(it), keep_all=True))
        lines(f'{name}_nms_nfa', lambda it, i, n=name: extract_nms(probs[n][i], it['valid'], T(it), keep_all=True))
    for name in ('P_v4', 'UNET_P'):
        lines(f'{name}_nfa', lambda it, i, n=name: extract_lines(probs[n][i], it['valid'], T(it), keep_all=True))

    # U-Net variants (step 2): every v5 OOF map; LAS heads and power heads
    v5 = [k for k in probs if k.startswith('UNET') and k not in ('UNET_L', 'UNET_P')]
    for name in v5:
        lines(f'{name}_nfa', lambda it, i, n=name: extract_lines(probs[n][i], it['valid'], T(it), keep_all=True))
        if name.endswith('_L'):
            lines(f'{name}_nms_nfa', lambda it, i, n=name: extract_nms(probs[n][i], it['valid'], T(it), keep_all=True))
    groups = {}
    for name in v5:
        m = re.match(r'(.*)_s(\d+)_([LP])$', name)
        if m:
            groups.setdefault(f'{m.group(1)}_{m.group(3)}', []).append(name)
    for g, members in groups.items():
        if len(members) < 2:
            continue
        keys = ('completeness_all_pos', 'correctness_pos', 'completeness_power', 'correctness_power')
        res['seeds'][g] = {'members': members,
                           **{k: [float(np.mean([res['lines'][f'{n}_nfa'][k] for n in members])),
                                  float(np.std([res['lines'][f'{n}_nfa'][k] for n in members], ddof=1))] for k in keys},
                           'AP_LAS': [float(np.mean([res['pixel'][n]['AP_LAS'] for n in members])),
                                      float(np.std([res['pixel'][n]['AP_LAS'] for n in members], ddof=1))],
                           'AP_power': [float(np.mean([res['pixel'][n]['AP_power'] for n in members])),
                                        float(np.std([res['pixel'][n]['AP_power'] for n in members], ddof=1))]}

    # Ensembles of seeds (mean probability) where available
    for g, members in groups.items():
        if len(members) >= 2:
            name = f'{g}_seedmean'
            probs[name] = [np.mean([probs[n][i] for n in members], axis=0) for i in range(len(items))]
            res['pixel'][name] = {'AP_LAS': pixel_scores(items, probs[name], 'yL')['ap_pooled'],
                                  'AP_power': pixel_scores(items, probs[name], 'yP')['ap_pooled']}
            lines(f'{name}_nfa', lambda it, i, n=name: extract_lines(probs[n][i], it['valid'], T(it), keep_all=True))
            if g.endswith('_L'):
                lines(f'{name}_nms_nfa', lambda it, i, n=name: extract_nms(probs[n][i], it['valid'], T(it), keep_all=True))

    # Edge diagnostics (step 3) on the main LAS outputs at eps = 0
    for tag in [k for k in segs if k.endswith('_nfa') and not k.endswith('@all') and
                (k.endswith(('_L_nfa', '_L_nms_nfa')) or k.startswith(('L_v4', 'UNET_L')) or '_L_seedmean' in k)]:
        res['edge_diag'][tag] = edge_diag(items, segs[tag])
        e = res['edge_diag'][tag]
        print(f"  edges {tag}: false {e['false_km']} km, on land-cover edges {e['false_on_landcover_edge_frac']:.2f} "
              f"(baseline {e['baseline_negative_area_on_edge_frac']:.2f}), tree lines {e['false_on_treeline_frac']:.2f}", flush=True)

    # Stage B (steps 1, 3, 5)
    las_src = args.stage_b_las if args.stage_b_las in probs else 'UNET_L'
    pow_srcs = [s for s in args.stage_b_power.split(',') if s in probs]
    extra = {f'p{s}': probs[s] for s in ['P_v4'] + pow_srcs}
    cand_tag = f"{las_src}_{'nms_' if args.stage_b_nms else ''}nfa@all"
    if cand_tag not in segs:
        fn = extract_nms if args.stage_b_nms else extract_lines
        lines(cand_tag[:-4], lambda it, i: fn(probs[las_src][i], it['valid'], T(it), keep_all=True))
    cand = [[s for s in o if s['nfa_log10'] < STAGE_B_EPS] for o in segs[cand_tag]]
    configs = {
        'B_v4features': (cand, {'pP_v4': probs['P_v4']}, False),
        'B_v5features': (cand, extra, True),
    }
    pw_cands = []
    for i, it in enumerate(items):
        extra_lines = []
        for s in ['P_v4'] + pow_srcs:
            tag = f'{s}_nfa@all'
            if tag not in segs:
                lines(f'{s}_nfa', lambda it_, j, n=s: extract_lines(probs[n][j], it_['valid'], T(it_), keep_all=True))
            extra_lines += [sg for sg in segs[tag][i] if sg['nfa_log10'] < STAGE_B_EPS]
        pw_cands.append(dedupe_union(cand[i], extra_lines, it))
    # Same union candidates and probability profiles, with and without the extended (edge/strip, straight-run)
    # features: the comparison decision rule 5 needs
    configs['B_v4features_union'] = (pw_cands, extra, False)
    configs['B_v5features_union'] = (pw_cands, extra, True)
    res['stage_b_setup'] = {'las_source': las_src, 'candidates': cand_tag, 'power_sources': ['P_v4'] + pow_srcs,
                            'candidate_eps': STAGE_B_EPS}
    rows_by = {}
    for cname, (cs, ex, extended) in configs.items():
        print(f'[{now()}] Stage B {cname}', flush=True)
        sb, rows = stage_b_v5(items, cs, probs[las_src], ex, extended=extended)
        res['stage_b'][cname] = sb
        rows_by[cname] = (cs, rows)
        pp = {(r['aid'], r['idx']): r for r in rows}
        for th in (0.3, 0.5, 0.7, 0.8, 0.9):
            out = [[sg for j, sg in enumerate(cs[i]) if (r := pp.get((it['aid'], j))) and r['p_power'] >= th]
                   for i, it in enumerate(items)]
            res['lines'][f'{cname}_power@p{th:g}'] = line_eval(items, out, refs)
        for th in (0.5, 0.3):
            out = [[sg for j, sg in enumerate(cs[i]) if (r := pp.get((it['aid'], j))) and r['p_none'] < th]
                   for i, it in enumerate(items)]
            res['lines'][f'{cname}_LAS@pnone<{th:g}'] = line_eval(items, out, refs)
            res['edge_diag'][f'{cname}_LAS@pnone<{th:g}'] = edge_diag(items, out)
        r7 = res['lines'][f'{cname}_power@p0.7']
        r5 = res['lines'][f'{cname}_LAS@pnone<0.5']
        print(f"  {cname}: power@0.7 C {r7['completeness_power']:.3f} K {r7['correctness_power']:.3f} | "
              f"LAS p_none<0.5 C {r5['completeness_all_pos']:.3f} K {r5['correctness_pos']:.3f} | acc {sb['accuracy_len']:.3f}", flush=True)

    for tag, r in res['lines'].items():
        r['aoi_bootstrap_95ci'] = aoi_bootstrap(r['per_aoi'])
    # GeoJSON of the union Stage B with v4 features (the configuration frozen for the test) for figures
    gdir = OUT / 'segments'
    gdir.mkdir(parents=True, exist_ok=True)
    cs, rows = rows_by['B_v4features_union']
    rm = {(r['aid'], r['idx']): r for r in rows}
    for i, it in enumerate(items):
        feats = [{'type': 'Feature', 'geometry': mapping(s['geom']),
                  'properties': {'nfa_log10': json_nfa(s['nfa_log10']), 'src': s.get('src'), 'truth': rm.get((it['aid'], j), {}).get('y'),
                                 'pred': rm.get((it['aid'], j), {}).get('pred'),
                                 'p_power': rm.get((it['aid'], j), {}).get('p_power'),
                                 'p_none': rm.get((it['aid'], j), {}).get('p_none')}}
                 for j, s in enumerate(cs[i])]
        save(gdir / f"{it['aid']}_stageB_v5_epsg3301.geojson", {'type': 'FeatureCollection', 'features': feats})
    res.update({'created_utc': now(), 'python_source_commit': commit(), 'runtime_s': round(time.time() - t0, 1),
                'aois': [it['aid'] for it in items], 'edge_diag_distance_m': EDGE_DIAG_M,
                'unet_logs': {f.stem: json.loads(f.read_text()) for f in sorted(OUT.glob('UNET*_log.json'))}})
    save(OUT / 'results_v5.json', res)
    print(f'[{now()}] done in {time.time() - t0:.0f}s', flush=True)


# ---------- frozen test on the fresh 10 x 10 km AOIs ----------

TEST_IDS = ('test_v5_01', 'test_v5_02', 'test_v5_03', 'test_v5_04')


def load_test_items():
    from subgrid.linear_v4_data import ALL_CLASSES
    items = []
    doc = load(OUT / 'cohort-test.json')
    for e in doc['aois']:
        aid = e['aoi_id']
        z = np.load(OUT / 'test_cache' / f'{aid}.npz')
        lab = np.load(OUT / 'test_labels' / f'{aid}.npz')
        valid = z['valid']
        yL = lab['y'].copy()
        yL[~valid] = -1
        items.append({'aid': aid, 'fold': -1, 'transform': z['transform'], 'shape': valid.shape, 'valid': valid,
                      'yP': z['yP'], 'dP': z['dP'], 'yL': yL, 'clsL': lab['cls'],
                      'd': {c: lab[f'd{c}'].astype('float32') for c in ALL_CLASSES},
                      'layers': {k[2:]: z[k] for k in z.files if k.startswith('L_')},
                      'ref': load(OUT / 'test_labels' / f'{aid}_reference_epsg3301.geojson')['features'],
                      'bounds': tuple(e['bounds'])})
    return items


def test_features(aid):
    z = np.load(OUT / 'test_cache' / f'{aid}.npz')
    return np.concatenate([z['X3'], z['X4']], axis=-1)


def line_eval_tiles(items, segs_per_aoi, refs_per_aoi, tile_px=200):
    """Per-tile counts (tile_px x tile_px pixels) with the same keys as line_eval's per_aoi, for a tile bootstrap."""
    from subgrid.linear_v4 import CLASSES, TOL, rasterise_lines, xy_to_rc
    tiles = {}

    def T(aid, r, c):
        k = f'{aid}:{r // tile_px}:{c // tile_px}'
        return tiles.setdefault(k, {'n_det': 0, 'n_det_pos': 0, 'n_det_power': 0, 'n_ref_pos': 0, 'n_ref_pos_hit': 0,
                                    'n_ref_power': 0, 'n_ref_power_hit': 0})
    for it, segs, refs in zip(items, segs_per_aoi, refs_per_aoi):
        det = rasterise_lines([s['geom'] for s in segs], it)
        D = ndimage.distance_transform_edt(~det) * RES if det.any() else np.full(it['shape'], np.inf)
        for c in CLASSES:
            for r, cc in refs[c]:
                t = T(it['aid'], r, cc)
                hit = D[r, cc] <= TOL[c]
                t['n_ref_pos'] += 1
                t['n_ref_pos_hit'] += int(hit)
                if c in (1, 2):
                    t['n_ref_power'] += 1
                    t['n_ref_power_hit'] += int(hit)
        xy = [shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
              for s in segs if s['geom'].length >= RES]
        if not xy:
            continue
        xy = np.vstack(xy)
        lab, inside = sample_class(it, xy)
        rows, cols, ok = xy_to_rc(xy, it['transform'], it['shape'])
        for r, cc, lb, ins in zip(rows, cols, lab, inside):
            if not ins:
                continue
            t = T(it['aid'], r, cc)
            t['n_det'] += 1
            t['n_det_pos'] += int(lb in CLASSES)
            t['n_det_power'] += int(lb in (1, 2))
    return tiles


def test(args):
    """Apply the frozen protocol (runs/linear-v5/protocol_v5.json) to the fresh test AOIs, once."""
    from subgrid.linear_v4 import hgb, sample_xy
    t0 = time.time()
    P = load(OUT / 'protocol_v5.json')
    dev = load_items(DEV_COHORT)
    tst = load_test_items()
    refs_t = [ref_samples(it) for it in tst]
    pred_dir = OUT / 'test_pred'
    pred_dir.mkdir(parents=True, exist_ok=True)
    res = {'protocol': P, 'pixel': {}, 'lines': {}, 'edge_diag': {}, 'per_aoi': {}}

    # 1. pixel maps on the test AOIs
    maps = {}
    n3, n4 = len(dev[0]['n3']), len(dev[0]['n4'])
    for name, ykey, max_pos in (('L_v4', 'yL', 12000), ('P_v4', 'yP', None)):
        f = pred_dir / f'HGB_{name}.npz'
        if not f.exists():
            X, y = sample_xy(dev, range(len(dev)), list(range(n3 + n4)), ykey, max_pos=max_pos)
            clf = hgb().fit(X, y)
            out = {}
            for it in tst:
                Xt = test_features(it['aid'])
                h, w = it['shape']
                q = clf.predict_proba(Xt.reshape(h * w, -1))[:, 1].reshape(h, w).astype('float32')
                q[~it['valid']] = np.nan
                out[it['aid']] = q
                del Xt
            np.savez_compressed(f, **out)
            print(f'[{now()}] HGB {name} fitted on all dev AOIs and applied', flush=True)
        z = np.load(f)
        maps[name] = [z[it['aid']] for it in tst]

    def unet_maps(spec, directory, ids):
        arrs = []
        for sd in spec['seeds']:
            z = np.load(directory / f"{spec['tag_prefix']}_s{sd}_{spec['head']}.npz")
            arrs.append([z[a] for a in ids])
        return [np.mean([a[i] for a in arrs], axis=0) for i in range(len(ids))]
    maps['LAS'] = unet_maps(P['las_map'], pred_dir, [it['aid'] for it in tst])
    maps['POW'] = unet_maps(P['power_map'], pred_dir, [it['aid'] for it in tst])
    dev_las = unet_maps(P['las_map'], OUT / 'oof', [it['aid'] for it in dev])
    dev_pow = unet_maps(P['power_map'], OUT / 'oof', [it['aid'] for it in dev])
    zd = np.load(V4 / 'oof' / 'P_v4.npz')
    dev_pv4 = [zd[it['aid']] for it in dev]
    for name, pr in maps.items():
        res['pixel'][name] = {'AP_LAS': pixel_scores(tst, pr, 'yL')['ap_pooled'],
                              'AP_power': pixel_scores(tst, pr, 'yP')['ap_pooled']}

    # 2. lines (eps fixed by the protocol)
    eps = P['eps_log10']
    centre = extract_nms if P['centreline'] == 'nms' else extract_lines
    T = lambda it: it['transform']
    allsegs = {
        'v4_L_v4_skeleton_nfa': [extract_lines(maps['L_v4'][i], it['valid'], T(it), keep_all=True) for i, it in enumerate(tst)],
        'v4_P_v4_nfa': [extract_lines(maps['P_v4'][i], it['valid'], T(it), keep_all=True) for i, it in enumerate(tst)],
        'v5_LAS': [centre(maps['LAS'][i], it['valid'], T(it), keep_all=True) for i, it in enumerate(tst)],
        'v5_power_map': [extract_lines(maps['POW'][i], it['valid'], T(it), keep_all=True) for i, it in enumerate(tst)],
    }
    outputs = {k: [[s for s in o if s['nfa_log10'] < eps] for o in v] for k, v in allsegs.items()}

    # 3. Stage B: fit on all development candidates (OOF maps), apply to test candidates
    sb = P['stage_b']
    cfn = extract_nms if sb['candidates_centreline'] == 'nms' else extract_lines

    def candidates(items, las, pow_, pv4):
        out = []
        for i, it in enumerate(items):
            base = [s for s in cfn(las[i], it['valid'], T(it), keep_all=True) if s['nfa_log10'] < sb['candidate_eps']]
            if sb['union_with_power_lines']:
                extra = [s for m in (pv4, pow_) for s in extract_lines(m[i], it['valid'], T(it), keep_all=True)
                         if s['nfa_log10'] < sb['candidate_eps']]
                base = dedupe_union(base, extra, it)
            out.append(base)
        return out
    cd = candidates(dev, dev_las, dev_pow, dev_pv4)
    ct = candidates(tst, maps['LAS'], maps['POW'], maps['P_v4'])
    names, Xd, rows_d = segment_table(dev, cd, dev_las, {'pP_v4': dev_pv4, 'pPOW': dev_pow}, sb['extended_features'])
    names_t, Xt, rows_t = segment_table(tst, ct, maps['LAS'], {'pP_v4': maps['P_v4'], 'pPOW': maps['POW']},
                                        sb['extended_features'])
    assert names == names_t
    clf = stage_b_clf().fit(Xd, np.array([r['y'] for r in rows_d]))
    pr = clf.predict_proba(Xt)
    ip = list(clf.classes_).index('power')
    for r, q in zip(rows_t, pr):
        r['p_power'] = float(q[ip])
        r['pred'] = str(clf.classes_[q.argmax()])
    pp = {(r['aid'], r['idx']): r for r in rows_t}
    for th in sorted(set([sb['power_threshold']] + sb['secondary_thresholds'])):
        outputs[f'v5_stageB_power@p{th:g}'] = [[s for j, s in enumerate(ct[i]) if (r := pp.get((it['aid'], j))) and
                                                r['p_power'] >= th] for i, it in enumerate(tst)]
    y_t = np.array([r['y'] for r in rows_t])
    pred_t = np.array([r['pred'] for r in rows_t])
    L_t = np.array([r['length_m'] for r in rows_t])
    res['stage_b'] = {'accuracy_len': float(L_t[y_t == pred_t].sum() / L_t.sum()), 'km': round(L_t.sum() / 1000, 1),
                      'n_dev_segments': len(rows_d), 'n_test_segments': len(rows_t)}

    # 4. metrics
    for k, segs in outputs.items():
        r = line_eval(tst, segs, refs_t)
        tiles = line_eval_tiles(tst, segs, refs_t, P['tile_bootstrap_px'])
        r['tile_bootstrap_95ci'] = aoi_bootstrap(tiles)
        r['n_tiles'] = len(tiles)
        res['lines'][k] = r
        print(f"  {k}: C {r['completeness_all_pos']:.3f} K {r['correctness_pos']:.3f} | power C {r['completeness_power']:.3f} "
              f"K {r['correctness_power']:.3f} | {r['detected_km']} km", flush=True)
    edge_items = []
    for it in tst:
        z = np.load(OUT / 'edges' / f"{it['aid']}.npz")
        it['edge'], it['d_edge'], it['d_tree'] = z['edge'], z['d_edge'].astype('float32'), z['d_tree'].astype('float32')
        edge_items.append(it)
    for k in ('v4_L_v4_skeleton_nfa', 'v5_LAS'):
        res['edge_diag'][k] = edge_diag(tst, outputs[k])
    gdir = OUT / 'test_segments'
    gdir.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(tst):
        feats = [{'type': 'Feature', 'geometry': mapping(s['geom']), 'properties': {'output': k, 'nfa_log10': json_nfa(s['nfa_log10'])}}
                 for k in ('v5_LAS', f"v5_stageB_power@p{sb['power_threshold']:g}", 'v4_L_v4_skeleton_nfa') for s in outputs[k][i]]
        save(gdir / f"{it['aid']}_epsg3301.geojson", {'type': 'FeatureCollection', 'features': feats})
    np.savez_compressed(pred_dir / 'v5_maps_used.npz', **{f"{k}__{it['aid']}": maps[k][i] for k in ('LAS', 'POW')
                                                          for i, it in enumerate(tst)})
    res.update({'created_utc': now(), 'python_source_commit': commit(), 'runtime_s': round(time.time() - t0, 1),
                'test_aois': [it['aid'] for it in tst]})
    save(OUT / 'results_test_v5.json', res)
    print(f'[{now()}] test done in {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--stage-b-las', default='UNET_L', help='probability map whose lines are Stage B candidates')
    p.add_argument('--stage-b-power', default='UNET_P', help='comma-separated power maps used as features/candidates')
    p.add_argument('--stage-b-nms', action='store_true', help='Stage B candidates from NMS centrelines')
    sub.add_parser('test')
    a = ap.parse_args()
    {'run': run, 'test': test}[a.cmd](a)


if __name__ == '__main__':
    main()
