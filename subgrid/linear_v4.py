"""v4: linear anthropogenic structure (LAS) detection on the 29 v3 development AOIs.

Design (development only; grouped 5-fold CV using the cohort's ``dev_fold``):

* Targets  P = v3 power-only weak labels (OSM power >= 35 kV, 15 m positive, 100 m ignore)
           L = LAS labels from ETAK + OSM (see ``linear_v4_data``)
* Features v3 = v3 Track B (2025 contrast + multi-scale bilateral + 2020-2025 multi-year), 158
           v4 = v3 + multi-scale Hessian strip detectors with oriented long-line integration
* Stage A  pixel HGB -> out-of-fold probability -> whole-AOI line extraction
           (hysteresis mask, skeleton, branch tracing, gap linking, a-contrario NFA test
           requiring a high-probability centre and low-probability flanks)
* Stage B  multiclass HGB on extracted segments (geometry, width, cross-profile, context)

All accuracy figures are agreement with mapped references (ETAK, OSM), not field truth.

Usage:
  python -m subgrid.linear_v4 run [--jobs 4]
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio.features
import shapely
from joblib import Parallel, delayed
from scipy import fft as sp_fft, ndimage, stats
from shapely.geometry import LineString, MultiLineString, mapping, shape
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from subgrid.corridor_data import commit, load, now, save
from subgrid.corridor_ml_v3 import FEATURE_ARM_GROUPS, build_features_v3, labels_for_aoi, load_aoi_v3, postprocess_v3
from subgrid.linear_v4_data import ALL_CLASSES, AOIS_DIR, CLASSES, IGNORE_CLASSES, OUT_DIR, cohort_dev

CACHE = OUT_DIR / 'cache'
RES = 10.0

# ---------- v4 strip features ----------

SIGMAS = (0.75, 1.5, 3.0, 5.0)
N_ANG = 16
PHIS = np.arange(N_ANG) * np.pi / N_ANG
LONG_HALF = (15, 30)          # px: 300 m and 600 m integration lines


def _fill(x):
    m = np.isfinite(x)
    return np.where(m, x, float(np.nanmedian(x)) if m.any() else 0.0).astype('float64')


def hessian_strips(x):
    """Scale-normalised Hessian strip response.

    Returns (valley, sigma_valley, along_angle_valley), (ridge, sigma_ridge, along_angle_ridge).
    Valley = strip darker than both sides; ridge = brighter. Angles are along-strip
    directions in (col, row) image coordinates, modulo pi.
    """
    x = _fill(x)
    bv, br = np.zeros_like(x), np.zeros_like(x)
    sv, sr = np.zeros_like(x), np.zeros_like(x)
    av, ar = np.zeros_like(x), np.zeros_like(x)
    for s in SIGMAS:
        s2 = s * s
        hxx = ndimage.gaussian_filter(x, s, order=(0, 2), mode='reflect') * s2
        hyy = ndimage.gaussian_filter(x, s, order=(2, 0), mode='reflect') * s2
        hxy = ndimage.gaussian_filter(x, s, order=(1, 1), mode='reflect') * s2
        tr = 0.5 * (hxx + hyy)
        d = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)
        lp, lm = tr + d, tr - d
        alpha = 0.5 * np.arctan2(2 * hxy, hxx - hyy)     # eigenvector of lp (across a valley)
        valley = np.maximum(lp - np.abs(lm), 0.0)
        ridge = np.maximum(-lm - np.abs(lp), 0.0)
        u = valley > bv
        bv[u], sv[u], av[u] = valley[u], s, alpha[u] + np.pi / 2
        u = ridge > br
        br[u], sr[u], ar[u] = ridge[u], s, alpha[u]
    return (bv, sv, av), (br, sr, ar)


def line_kernel(half, phi):
    n = 2 * half + 1
    k = np.zeros((n, n))
    for t in np.linspace(-half, half, 4 * half + 1):
        c, r = half + t * np.cos(phi), half + t * np.sin(phi)
        c0, r0 = int(np.floor(c)), int(np.floor(r))
        fc, fr = c - c0, r - r0
        for dr, wr in ((0, 1 - fr), (1, fr)):
            for dc, wc in ((0, 1 - fc), (1, fc)):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < n and 0 <= cc < n:
                    k[rr, cc] += wr * wc
    return k / k.sum()


LINE_KERNELS = {h: np.stack([line_kernel(h, p) for p in PHIS]) for h in LONG_HALF}
_KF_CACHE = {}


def oriented_integration(E, theta, half):
    """Integrate strip evidence along lines of angle phi, weighting by orientation agreement."""
    ks = LINE_KERNELS[half]
    n = ks.shape[-1]
    r = n // 2
    h, w = E.shape
    fh = sp_fft.next_fast_len(h + 2 * r + n - 1)
    fw = sp_fft.next_fast_len(w + 2 * r + n - 1)
    key = (half, fh, fw)
    if key not in _KF_CACHE:
        _KF_CACHE[key] = sp_fft.rfft2(ks, s=(fh, fw), axes=(-2, -1))
    kf = _KF_CACHE[key]
    acc = np.empty((N_ANG, h, w), 'float32')
    for i, phi in enumerate(PHIS):
        src = np.pad(E * np.cos(theta - phi) ** 4, r, mode='reflect')
        conv = sp_fft.irfft2(sp_fft.rfft2(src, s=(fh, fw)) * kf[i], s=(fh, fw))
        acc[i] = conv[2 * r: 2 * r + h, 2 * r: 2 * r + w]
    mx = acc.max(0)
    return mx, mx - acc.mean(0)


def base_layers(a):
    r = a['refl25']
    nd = lambda p, q: ((r[p] - r[q]) / (r[p] + r[q] + 1e-6)).astype('float32')
    bm = {b: i for i, b in enumerate(a['my_bands'])}
    cube = a['refl_my']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        my_ndvi = (cube[:, bm['B08']] - cube[:, bm['B04']]) / (cube[:, bm['B08']] + cube[:, bm['B04']] + 1e-6)
        q25, med, q75 = np.nanquantile(my_ndvi, [0.25, 0.5, 0.75], axis=0)
        b11_med = np.nanmedian(cube[:, bm['B11']], axis=0)
    wc = a['wc']
    return {
        'NDVI': nd('B08', 'B04'), 'NDMI': nd('B8A', 'B11'), 'B11': r['B11'].astype('float32'),
        'B08': r['B08'].astype('float32'), 'B04': r['B04'].astype('float32'),
        'myNDVI_med': med.astype('float32'), 'myNDVI_iqr': (q75 - q25).astype('float32'),
        'myB11_med': b11_med.astype('float32'),
        'wc_tree': (wc == 10).astype('float32'), 'wc_grass': np.isin(wc, (20, 30)).astype('float32'),
        'wc_crop': (wc == 40).astype('float32'), 'wc_built': (wc == 50).astype('float32'),
        'wc_water': np.isin(wc, (80, 90, 95)).astype('float32'),
    }


STRIP_BASES = ('NDVI', 'NDMI', 'B11', 'B08', 'myNDVI_med', 'myB11_med')


def strip_features(layers):
    f = {}
    for b in STRIP_BASES:
        (ev, sv, av), (er, sr, ar) = hessian_strips(layers[b])
        for pol, E, S, A in (('val', ev, sv, av), ('rid', er, sr, ar)):
            f[f'v4_{b}_{pol}'] = E
            f[f'v4_{b}_{pol}_sigma'] = S
            m15, _ = oriented_integration(E, A, 15)
            m30, c30 = oriented_integration(E, A, 30)
            f[f'v4_{b}_{pol}_L300'] = m15
            f[f'v4_{b}_{pol}_L600'] = m30
            f[f'v4_{b}_{pol}_L600coh'] = c30
    return f


# ---------- per-AOI preparation (cached) ----------

def prepare_aoi(aid, aois_dir=None, cache=None):
    cache = cache or CACHE
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f'{aid}.npz'
    if out.exists():
        return aid
    a = load_aoi_v3((aois_dir or AOIS_DIR) / aid)
    names, groups, X = build_features_v3(a)
    keep = [i for i, n in enumerate(names) if groups[n] in FEATURE_ARM_GROUPS['trackB_multiyear']]
    X3 = X[:, :, keep].astype('float32')
    n3 = [names[i] for i in keep]
    layers = base_layers(a)
    sf = strip_features(layers)
    n4 = list(sf)
    X4 = np.stack([sf[n] for n in n4], axis=-1).astype('float32')
    yP, dP, _ = labels_for_aoi(a)
    np.savez(out, X3=X3, X4=X4, n3=np.array(n3), n4=np.array(n4), yP=yP, dP=dP.astype('float32'),
             valid=a['valid'], transform=np.array(a['transform'])[:6],
             **{f'L_{k}': v for k, v in layers.items()})
    return aid


def load_items(cohort):
    _, aois = cohort_dev(cohort)
    items = []
    for e in aois:
        aid = e['aoi_id']
        z = np.load(CACHE / f'{aid}.npz')
        lab = np.load(OUT_DIR / 'labels' / f'{aid}.npz')
        valid = z['valid']
        yL = lab['y'].copy()
        yL[~valid] = -1
        t = z['transform']
        ref = load(OUT_DIR / 'labels' / f'{aid}_reference_epsg3301.geojson')['features']
        items.append({
            'aid': aid, 'entry': e, 'fold': int(e['dev_fold']),
            'X': np.concatenate([z['X3'], z['X4']], axis=-1),
            'n3': list(z['n3']), 'n4': list(z['n4']),
            'yP': z['yP'], 'dP': z['dP'], 'yL': yL, 'clsL': lab['cls'], 'valid': valid,
            'd': {c: lab[f'd{c}'].astype('float32') for c in ALL_CLASSES},
            'transform': t, 'shape': valid.shape,
            'layers': {k[2:]: z[k] for k in z.files if k.startswith('L_')},
            'ref': ref, 'bounds': tuple(e['bounds']),
        })
    return items


# ---------- pixel models ----------

def sample_xy(items, idx, cols, ykey, max_pos=None, max_neg=12000, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for i in idx:
        it = items[i]
        y = it[ykey]
        pos, neg = np.argwhere(y == 1), np.argwhere(y == 0)
        if max_pos and len(pos) > max_pos:
            pos = pos[rng.choice(len(pos), max_pos, replace=False)]
        if len(neg) > max_neg:
            neg = neg[rng.choice(len(neg), max_neg, replace=False)]
        pts = np.vstack([pos, neg])
        Xs.append(it['X'][pts[:, 0], pts[:, 1]][:, cols])
        ys.append(y[pts[:, 0], pts[:, 1]])
    return np.vstack(Xs), np.concatenate(ys)


def hgb(seed=0):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                                          l2_regularization=1.0, max_iter=200, class_weight='balanced',
                                          random_state=seed)


def cv_predict(items, cols, ykey, max_pos):
    folds = sorted({it['fold'] for it in items})
    oof = [None] * len(items)
    for k in folds:
        tr = [i for i, it in enumerate(items) if it['fold'] != k]
        X, y = sample_xy(items, tr, cols, ykey, max_pos=max_pos)
        clf = hgb().fit(X, y)
        for i, it in enumerate(items):
            if it['fold'] == k:
                h, w = it['shape']
                p = clf.predict_proba(it['X'].reshape(h * w, -1)[:, cols])[:, 1].reshape(h, w).astype('float32')
                p[~it['valid']] = np.nan
                oof[i] = p
        print(f'    fold {k} done ({len(y)} samples)', flush=True)
    return oof


def pixel_scores(items, probs, ykey):
    ys = np.concatenate([it[ykey][it[ykey] >= 0] for it in items])
    ps = np.concatenate([np.nan_to_num(p)[it[ykey] >= 0] for it, p in zip(items, probs)])
    per = []
    for it, p in zip(items, probs):
        m = it[ykey] >= 0
        yy = it[ykey][m] == 1
        per.append(float(average_precision_score(yy, np.nan_to_num(p)[m])) if yy.any() else None)
    vals = [v for v in per if v is not None]
    return {'ap_pooled': float(average_precision_score(ys == 1, ps)), 'roc_auc': float(roc_auc_score(ys == 1, ps)),
            'prevalence': float(np.mean(ys == 1)), 'ap_mean_aoi': float(np.mean(vals)),
            'ap_per_aoi': dict(zip([it['aid'] for it in items], per))}


def unsupervised_score(it):
    """Training-free baseline: max over bases/polarities of per-AOI robust z of 600 m oriented strip evidence."""
    cols = [j for j, n in enumerate(it['n4']) if n.endswith('_L600')]
    X = it['X'][:, :, len(it['n3']):][:, :, cols]
    z = []
    for j in range(X.shape[-1]):
        v = X[:, :, j]
        med = np.nanmedian(v[it['valid']])
        mad = np.nanmedian(np.abs(v[it['valid']] - med)) * 1.4826 + 1e-9
        z.append((v - med) / mad)
    s = np.max(np.stack(z), axis=0).astype('float32')
    s[~it['valid']] = np.nan
    return s


# ---------- whole-AOI line extraction ----------

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _order_path(coords):
    cs = {tuple(c) for c in coords}
    deg = {c: sum((c[0] + dr, c[1] + dc) in cs for dr, dc in N8) for c in cs}
    start = min(cs, key=lambda c: (deg[c], c))
    path, seen, cur = [start], {start}, start
    while True:
        nbrs = [(cur[0] + dr, cur[1] + dc) for dr, dc in N8 if (cur[0] + dr, cur[1] + dc) in cs and (cur[0] + dr, cur[1] + dc) not in seen]
        if not nbrs:
            break
        nbrs.sort(key=lambda c: abs(c[0] - cur[0]) + abs(c[1] - cur[1]))
        cur = nbrs[0]
        seen.add(cur)
        path.append(cur)
    return path


def skeleton_branches(mask):
    """Split a skeleton into branches at junctions; each branch is extended to adjacent junction pixels."""
    sk = skeletonize(mask)
    nb = ndimage.convolve(sk.astype(np.int16), np.ones((3, 3), np.int16), mode='constant') - 1
    junction = sk & (nb >= 3)
    br = sk & ~junction
    lab, n = ndimage.label(br, structure=np.ones((3, 3)))
    jset = {tuple(c) for c in np.argwhere(junction)}
    paths = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        coords = np.argwhere(lab[sl] == i) + [sl[0].start, sl[1].start]
        p = _order_path(coords)
        for end_idx in (0, -1):
            e = p[end_idx]
            js = [(e[0] + dr, e[1] + dc) for dr, dc in N8 if (e[0] + dr, e[1] + dc) in jset]
            if js:
                if end_idx == 0:
                    p = [js[0]] + p
                else:
                    p = p + [js[0]]
        if len(p) >= 2:
            paths.append(p)
    return paths


def rc_to_xy(rc, t):
    rc = np.asarray(rc, float)
    return np.column_stack([t[2] + (rc[:, 1] + 0.5) * t[0], t[5] + (rc[:, 0] + 0.5) * t[4]])


def xy_to_rc(xy, t, shape_):
    xy = np.asarray(xy, float)
    cols = np.floor((xy[:, 0] - t[2]) / t[0]).astype(int)
    rows = np.floor((xy[:, 1] - t[5]) / t[4]).astype(int)
    ok = (rows >= 0) & (rows < shape_[0]) & (cols >= 0) & (cols < shape_[1])
    return rows, cols, ok


def sample_raster(arr, xy, t):
    rows, cols, ok = xy_to_rc(xy, t, arr.shape)
    out = np.full(len(rows), np.nan, 'float32')
    out[ok] = arr[rows[ok], cols[ok]]
    return out


def _end_dir(line, at_start, back=50.0):
    L = line.length
    if at_start:
        a, b = line.interpolate(min(back, L)), line.interpolate(0)
    else:
        a, b = line.interpolate(max(L - back, 0)), line.interpolate(L)
    v = np.array([b.x - a.x, b.y - a.y])
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def link_gaps(lines, max_gap=100.0, max_angle_deg=30.0, junction_r=30.0):
    """Greedy endpoint linking: good continuation through junctions and across gaps.

    Ends closer than ``junction_r`` (typically branches meeting at a skeleton junction) are
    paired when their outward directions are anti-parallel within ``max_angle_deg``; farther
    ends (up to ``max_gap``) also need the bridge itself to be collinear with both ends.
    """
    from scipy.spatial import cKDTree
    ends = []
    for i, ln in enumerate(lines):
        if ln.length < 20:
            continue
        for at_start in (True, False):
            p = ln.coords[0] if at_start else ln.coords[-1]
            ends.append((i, np.array(p), _end_dir(ln, at_start)))
    if len(ends) < 2:
        return []
    cand = []
    cos_max = np.cos(np.radians(max_angle_deg))
    tree = cKDTree(np.array([e[1] for e in ends]))
    for a, b in tree.query_pairs(max_gap):
        ia, pa, da = ends[a]
        ib, pb, db = ends[b]
        if ia == ib:
            continue
        g = pb - pa
        dist = np.linalg.norm(g)
        if dist < junction_r:
            if da @ (-db) >= cos_max:
                cand.append((dist, a, b))
            continue
        gu = g / dist
        if da @ gu >= cos_max and db @ (-gu) >= cos_max:
            cand.append((dist, a, b))
    used, links = set(), []
    for dist, a, b in sorted(cand):
        if a in used or b in used:
            continue
        used.update((a, b))
        links.append(LineString([ends[a][1], ends[b][1]]))
    return links


def nfa_log10(line, p, t, q_by_tau, n_tests_log10, half_width, step=20.0, flank_extra=20.0):
    """a-contrario test: k of n decorrelated samples have centre p >= tau and at least one flank < tau.

    Under the null (no structure) a sample succeeds with probability <= q_tau, the AOI
    fraction of pixels with p >= tau. NFA = N_tests * P[Binom(n, q) >= k], minimised over tau.
    """
    L = line.length
    n = max(int(L // step), 1)
    s = np.linspace(min(step / 2, L / 2), max(L - step / 2, L / 2), n)
    pts = shapely.line_interpolate_point(line, s)
    pa = shapely.line_interpolate_point(line, np.clip(s - 5, 0, L))
    pb = shapely.line_interpolate_point(line, np.clip(s + 5, 0, L))
    xy = shapely.get_coordinates(pts)
    d = shapely.get_coordinates(pb) - shapely.get_coordinates(pa)
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    nrm[nrm == 0] = 1
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / nrm
    off = min(half_width + flank_extra, 80.0)
    c = np.nan_to_num(sample_raster(p, xy, t))
    l_ = sample_raster(p, xy + normal * off, t)
    r_ = sample_raster(p, xy - normal * off, t)
    l_ = np.where(np.isfinite(l_), l_, 0.0)
    r_ = np.where(np.isfinite(r_), r_, 0.0)
    best = np.inf
    for tau, q in q_by_tau.items():
        if q <= 0 or q >= 1:
            continue
        k = int(np.sum((c >= tau) & (np.minimum(l_, r_) < tau)))
        if k == 0:
            continue
        lp = stats.binom.logsf(k - 1, n, q) / np.log(10)
        best = min(best, n_tests_log10 + np.log10(len(q_by_tau)) + lp)
    return float(best), n


TAUS = (0.3, 0.4, 0.5, 0.6, 0.7)
EPS_SWEEP = (8.0, 4.0, 2.0, 0.0, -2.0, -4.0, -8.0)
STAGE_B_EPS = 8.0


def extract_lines(p, valid, t, low=0.4, high=0.6, max_width=150.0, use_nfa=True, link=True, mask=None,
                  eps_log10=0.0, keep_all=False, width_mask=None):
    """Return list of dicts with geometry (EPSG:3301 LineString) and attributes.

    ``mask`` is the region whose skeleton gives the centrelines (default: hysteresis of p);
    ``width_mask`` is the region whose distance transform gives line width (default: ``mask``).
    """
    if mask is None:
        p0 = np.nan_to_num(p)
        mask = apply_hysteresis_threshold(p0, low, high) & valid
    if not mask.any():
        return []
    edt = ndimage.distance_transform_edt(mask if width_mask is None else width_mask) * RES
    branches = []
    for path in skeleton_branches(mask):
        xy = rc_to_xy(path, t)
        ln = LineString(xy).simplify(RES)
        if ln.length >= RES:
            branches.append(ln)
    if not use_nfa:
        return [{'geom': ln, 'nfa_log10': None, 'width_m': None} for ln in branches]
    p0 = np.nan_to_num(p)
    links = link_gaps(branches) if link else []
    merged = shapely.line_merge(shapely.union_all(branches + links)) if links else MultiLineString(branches)
    lines = [merged] if isinstance(merged, LineString) else list(getattr(merged, 'geoms', []))
    q_by_tau = {tau: float(np.mean(p0[valid] >= tau)) for tau in TAUS}
    n_tests = np.log10(valid.size * N_ANG)     # one test per pixel x orientation (x len(TAUS) inside)
    out = []
    for ln in lines:
        if ln.length < 2 * RES:
            continue
        xy = shapely.get_coordinates(shapely.line_interpolate_point(ln, np.arange(0, ln.length, RES)))
        w = sample_raster(edt, xy, t)
        width = 2.0 * float(np.nanmedian(w)) if np.isfinite(w).any() else 0.0
        if width > max_width:
            continue
        nfa, n = nfa_log10(ln, p0, t, q_by_tau, n_tests, width / 2)
        if keep_all or nfa < eps_log10:
            nfa = min(nfa, 99.0)
            out.append({'geom': ln.simplify(RES), 'nfa_log10': nfa, 'width_m': width, 'n_samples': n})
    return out


# ---------- line-level evaluation ----------

TOL = {1: 40.0, 2: 25.0, 3: 25.0, 4: 20.0, 5: 20.0, 6: 20.0, 7: 20.0, 8: 20.0}
TOL_IGNORE = 20.0
GROUP = {1: 'power', 2: 'power', 3: 'road', 4: 'road', 5: 'rail', 6: 'cutline', 7: 'pipeline', 8: 'ditch',
         20: 'other_line', 21: 'other_line', 22: 'other_line', 23: 'other_line'}


def ref_samples(it, step=RES):
    """Reference samples per class: pixel (row, col) of 10 m samples inside AOI and valid."""
    t = it['transform']
    aoi = shapely.box(*it['bounds'])
    out = {c: [] for c in ALL_CLASSES}
    for f in it['ref']:
        g = shape(f['geometry']).intersection(aoi)
        for ln in ([g] if isinstance(g, LineString) else [x for x in getattr(g, 'geoms', []) if isinstance(x, LineString)]):
            if ln.length < step:
                continue
            xy = shapely.get_coordinates(shapely.line_interpolate_point(ln, np.arange(step / 2, ln.length, step)))
            rows, cols, ok = xy_to_rc(xy, t, it['shape'])
            sel = ok.copy()
            sel[ok] = it['valid'][rows[ok], cols[ok]]
            out[f['properties']['cls']].append(np.column_stack([rows[sel], cols[sel]]))
    return {c: (np.vstack(v) if v else np.zeros((0, 2), int)) for c, v in out.items()}


def rasterise_lines(geoms, it):
    if not geoms:
        return np.zeros(it['shape'], bool)
    t = it['transform']
    from affine import Affine
    tr = Affine(t[0], t[1], t[2], t[3], t[4], t[5])
    return rasterio.features.rasterize([(mapping(g), 1) for g in geoms], out_shape=it['shape'], transform=tr,
                                       all_touched=True, dtype='uint8').astype(bool)


def sample_class(it, xy):
    """For detected-line samples: matched positive class (or 20 for ignore-class line, 0 for none)."""
    t = it['transform']
    rows, cols, ok = xy_to_rc(xy, t, it['shape'])
    lab = np.zeros(len(rows), int)
    inside = ok.copy()
    inside[ok] = it['valid'][rows[ok], cols[ok]]
    best = np.full(len(rows), np.inf)
    for c in CLASSES:
        d = np.full(len(rows), np.inf)
        d[inside] = it['d'][c][rows[inside], cols[inside]]
        ratio = d / TOL[c]
        m = (ratio <= 1) & (ratio < best)
        lab[m], best[m] = c, ratio[m]
    for c in IGNORE_CLASSES:
        d = np.full(len(rows), np.inf)
        d[inside] = it['d'][c][rows[inside], cols[inside]]
        lab[(lab == 0) & (d <= TOL_IGNORE)] = 20
    return lab, inside


def line_eval(items, segs_per_aoi, refs_per_aoi, power_only=False):
    """Length-based completeness per class and correctness, pooled over AOIs."""
    comp_hit = {c: 0 for c in CLASSES}
    comp_n = {c: 0 for c in CLASSES}
    corr = {'pos': 0, 'pos_or_ignore': 0, 'power': 0, 'n': 0}
    per_aoi = {}
    for it, segs, refs in zip(items, segs_per_aoi, refs_per_aoi):
        det = rasterise_lines([s['geom'] for s in segs], it)
        D = ndimage.distance_transform_edt(~det) * RES if det.any() else np.full(it['shape'], np.inf)
        a_hit, a_n = {}, {}
        for c in CLASSES:
            rc = refs[c]
            if len(rc):
                hit = int(np.sum(D[rc[:, 0], rc[:, 1]] <= TOL[c]))
                comp_hit[c] += hit
                comp_n[c] += len(rc)
                a_hit[c], a_n[c] = hit, len(rc)
        xy = [shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
              for s in segs if s['geom'].length >= RES]
        n_det = n_pos = n_any = n_pow = 0
        if xy:
            xy = np.vstack(xy)
            lab, inside = sample_class(it, xy)
            n_det = int(inside.sum())
            n_pos = int(np.sum(inside & np.isin(lab, list(CLASSES))))
            n_any = int(np.sum(inside & (lab > 0)))
            n_pow = int(np.sum(inside & np.isin(lab, (1, 2))))
        corr['n'] += n_det
        corr['pos'] += n_pos
        corr['pos_or_ignore'] += n_any
        corr['power'] += n_pow
        pw_n = a_n.get(1, 0) + a_n.get(2, 0)
        per_aoi[it['aid']] = {
            'n_det': n_det, 'n_det_pos': n_pos, 'n_det_power': n_pow,
            'n_ref_pos': int(sum(a_n.values())), 'n_ref_pos_hit': int(sum(a_hit.values())),
            'n_ref_power': int(pw_n), 'n_ref_power_hit': int(a_hit.get(1, 0) + a_hit.get(2, 0)),
            'detected_km': round(n_det * RES / 1000, 2),
            'correctness_pos': (n_pos / n_det) if n_det else None,
            'correctness_power': (n_pow / n_det) if n_det else None,
            'completeness_power': ((a_hit.get(1, 0) + a_hit.get(2, 0)) / pw_n) if pw_n else None,
            'completeness_all_pos': (sum(a_hit.values()) / sum(a_n.values())) if a_n else None,
        }
    res = {
        'completeness_by_class': {CLASSES[c]: (comp_hit[c] / comp_n[c] if comp_n[c] else None) for c in CLASSES},
        'reference_km_by_class': {CLASSES[c]: round(comp_n[c] * RES / 1000, 1) for c in CLASSES},
        'completeness_all_pos': sum(comp_hit.values()) / max(sum(comp_n.values()), 1),
        'completeness_power': (comp_hit[1] + comp_hit[2]) / max(comp_n[1] + comp_n[2], 1),
        'completeness_power_hv': comp_hit[1] / max(comp_n[1], 1),
        'detected_km': round(corr['n'] * RES / 1000, 1),
        'correctness_pos': corr['pos'] / max(corr['n'], 1),
        'correctness_pos_or_ignore': corr['pos_or_ignore'] / max(corr['n'], 1),
        'correctness_power': corr['power'] / max(corr['n'], 1),
        'per_aoi': per_aoi,
    }
    c, k = res['completeness_all_pos'], res['correctness_pos']
    res['f_all_pos'] = 2 * c * k / (c + k) if c + k else 0.0
    c, k = res['completeness_power'], res['correctness_power']
    res['f_power'] = 2 * c * k / (c + k) if c + k else 0.0
    return res


def aoi_bootstrap(per_aoi, n_boot=2000, seed=0):
    """95% intervals by resampling AOIs (pooled ratios recomputed per resample)."""
    rng = np.random.default_rng(seed)
    keys = list(per_aoi)
    arr = {k: np.array([per_aoi[a][k] for a in keys], float) for k in
           ('n_det', 'n_det_pos', 'n_det_power', 'n_ref_pos', 'n_ref_pos_hit', 'n_ref_power', 'n_ref_power_hit')}
    out = {m: [] for m in ('completeness_all_pos', 'correctness_pos', 'completeness_power', 'correctness_power')}
    for _ in range(n_boot):
        idx = rng.integers(0, len(keys), len(keys))
        g = {k: v[idx].sum() for k, v in arr.items()}
        out['completeness_all_pos'].append(g['n_ref_pos_hit'] / max(g['n_ref_pos'], 1))
        out['correctness_pos'].append(g['n_det_pos'] / max(g['n_det'], 1))
        out['completeness_power'].append(g['n_ref_power_hit'] / max(g['n_ref_power'], 1))
        out['correctness_power'].append(g['n_det_power'] / max(g['n_det'], 1))
    return {m: [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)] for m, v in out.items()}


# ---------- Stage B segment classification ----------

SEG_LAYERS = ('NDVI', 'NDMI', 'B11', 'B08', 'myNDVI_med', 'myNDVI_iqr', 'wc_tree', 'wc_grass', 'wc_crop',
              'wc_built', 'wc_water')
SEG_CLASSES = ['power', 'road', 'rail', 'cutline', 'pipeline', 'ditch', 'other_line', 'none']


def segment_features(seg, it, p, extra=None):
    ln = seg['geom']
    t = it['transform']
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
    hw = max((seg.get('width_m') or 20.0) / 2, 5.0)
    coords = np.asarray(ln.coords)
    seglens = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    vecs = np.diff(coords, axis=0)
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(ang)))) if len(ang) > 1 else np.array([0.0])
    chord = np.linalg.norm(coords[-1] - coords[0])
    f = {
        'length_m': L, 'straightness': chord / L if L else 0, 'vertices_per_km': len(coords) / max(L / 1000, 1e-3),
        'mean_turn_deg': float(np.degrees(turn.mean())), 'max_turn_deg': float(np.degrees(turn.max())),
        'longest_straight_m': float(seglens.max()), 'width_m': seg.get('width_m') or 0.0,
        'nfa_log10': seg.get('nfa_log10') or 0.0,
        'p_mean': float(np.nanmean(sample_raster(p, xy, t))), 'p_q10': float(np.nanquantile(sample_raster(p, xy, t), 0.1)),
        'orient_ns': float(abs(np.cos(np.arctan2(coords[-1][1] - coords[0][1], coords[-1][0] - coords[0][0])))),
    }
    for ename, earr in (extra or {}).items():
        v = sample_raster(earr, xy, t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            f[f'{ename}_mean'] = float(np.nanmean(v))
            f[f'{ename}_q10'] = float(np.nanquantile(v, 0.1)) if np.isfinite(v).any() else np.nan
            f[f'{ename}_q90'] = float(np.nanquantile(v, 0.9)) if np.isfinite(v).any() else np.nan
    for name in SEG_LAYERS:
        arr = it['layers'][name]
        c = sample_raster(arr, xy, t)
        nl = sample_raster(arr, xy + normal * (hw + 20), t)
        nr = sample_raster(arr, xy - normal * (hw + 20), t)
        fl = sample_raster(arr, xy + normal * (hw + 60), t)
        fr = sample_raster(arr, xy - normal * (hw + 60), t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            cm = float(np.nanmean(c))
            near = float(np.nanmean(np.concatenate([nl, nr])))
            far = float(np.nanmean(np.concatenate([fl, fr])))
            f[f'{name}_centre'] = cm
            f[f'{name}_near'] = near
            f[f'{name}_far'] = far
            f[f'{name}_c_minus_near'] = cm - near
            f[f'{name}_asym'] = float(abs(np.nanmean(nl) - np.nanmean(nr)))
    return f


def segment_truth(seg, it):
    ln = seg['geom']
    s = np.arange(RES / 2, ln.length, RES) if ln.length > RES else np.array([ln.length / 2])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(ln, s))
    lab, inside = sample_class(it, xy)
    lab = lab[inside]
    if not len(lab):
        return 'none', 0.0
    groups = np.array([GROUP.get(int(v), 'none') if v else 'none' for v in lab])
    vals, cnt = np.unique(groups, return_counts=True)
    # Prefer a mapped class if it covers at least 40% of the segment.
    order = np.argsort(-cnt)
    for j in order:
        if vals[j] != 'none' and cnt[j] / len(groups) >= 0.4:
            return str(vals[j]), float(cnt[j] / len(groups))
    return 'none', float(np.mean(groups == 'none'))


def stage_b(items, segs_per_aoi, probs, extra_probs=None):
    rows, feats = [], []
    for i, (it, segs, p) in enumerate(zip(items, segs_per_aoi, probs)):
        extra = {k: v[i] for k, v in (extra_probs or {}).items()}
        for j, sgm in enumerate(segs):
            if sgm['geom'].length < 2 * RES:
                continue
            f = segment_features(sgm, it, p, extra)
            y, purity = segment_truth(sgm, it)
            rows.append({'aid': it['aid'], 'fold': it['fold'], 'idx': j, 'y': y, 'purity': purity, 'length_m': sgm['geom'].length})
            feats.append(f)
    names = list(feats[0])
    X = np.array([[f[n] for n in names] for f in feats], float)
    y = np.array([r['y'] for r in rows])
    fold = np.array([r['fold'] for r in rows])
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(SEG_CLASSES)))
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                             l2_regularization=1.0, max_iter=200, class_weight='balanced', random_state=0)
        clf.fit(X[tr], y[tr])
        pr = clf.predict_proba(X[te])
        for ci, cname in enumerate(clf.classes_):
            proba[te, SEG_CLASSES.index(cname)] = pr[:, ci]
        pred[te] = clf.classes_[pr.argmax(1)]
    lengths = np.array([r['length_m'] for r in rows])
    labels_ = [c for c in SEG_CLASSES if c in set(y) | set(pred)]
    cm_count = confusion_matrix(y, pred, labels=labels_)
    cm_len = np.zeros_like(cm_count, float)
    for a_, b_, L in zip(y, pred, lengths):
        cm_len[labels_.index(a_), labels_.index(b_)] += L / 1000
    per_class = {}
    for c in labels_:
        tp = lengths[(y == c) & (pred == c)].sum()
        fp = lengths[(y != c) & (pred == c)].sum()
        fn = lengths[(y == c) & (pred != c)].sum()
        per_class[c] = {'precision_len': tp / (tp + fp) if tp + fp else None, 'recall_len': tp / (tp + fn) if tp + fn else None,
                        'support_segments': int((y == c).sum()), 'support_km': round(lengths[y == c].sum() / 1000, 2)}
    for r, pp, pv in zip(rows, pred, proba):
        r['pred'] = str(pp)
        r['p_power'] = float(pv[SEG_CLASSES.index('power')])
    return {'feature_names': names, 'labels': labels_, 'confusion_count': cm_count.tolist(),
            'confusion_km': np.round(cm_len, 2).tolist(), 'per_class': per_class,
            'accuracy_len': float(lengths[y == pred].sum() / lengths.sum())}, rows


# ---------- experiment ----------

def run(args):
    t0 = time.time()
    _, aois = cohort_dev(args.cohort)
    print(f'[{now()}] preparing {len(aois)} AOIs (cached features)', flush=True)
    Parallel(n_jobs=args.jobs, verbose=0)(delayed(prepare_aoi)(e['aoi_id']) for e in aois)
    items = load_items(args.cohort)
    n3, n4 = items[0]['n3'], items[0]['n4']
    cols_v3 = list(range(len(n3)))
    cols_v4 = list(range(len(n3) + len(n4)))
    print(f'[{now()}] features: v3 {len(cols_v3)}, v4 {len(cols_v4)}; prep {time.time() - t0:.0f}s', flush=True)
    refs = [ref_samples(it) for it in items]

    arms = {
        'P_v3': (cols_v3, 'yP', None),
        'P_v4': (cols_v4, 'yP', None),
        'L_v3': (cols_v3, 'yL', 12000),
        'L_v4': (cols_v4, 'yL', 12000),
    }
    probs, results = {}, {'pixel': {}, 'lines': {}}
    pdir = OUT_DIR / 'oof'
    pdir.mkdir(parents=True, exist_ok=True)
    for name, (cols, ykey, max_pos) in arms.items():
        f = pdir / f'{name}.npz'
        if f.exists():
            z = np.load(f)
            probs[name] = [z[it['aid']] for it in items]
        else:
            print(f'[{now()}] CV {name}', flush=True)
            probs[name] = cv_predict(items, cols, ykey, max_pos)
            np.savez_compressed(f, **{it['aid']: p for it, p in zip(items, probs[name])})
        results['pixel'][name] = {'vs_power_labels': pixel_scores(items, probs[name], 'yP'),
                                  'vs_LAS_labels': pixel_scores(items, probs[name], 'yL')}
        print(f"  {name}: AP vs P {results['pixel'][name]['vs_power_labels']['ap_pooled']:.3f}  "
              f"AP vs LAS {results['pixel'][name]['vs_LAS_labels']['ap_pooled']:.3f}", flush=True)
    for extra in ('UNET_L', 'UNET_P'):
        f = pdir / f'{extra}.npz'
        if f.exists():
            z = np.load(f)
            probs[extra] = [z[it['aid']] for it in items]
    if 'UNET_L' in probs:
        probs['ENS_L'] = [0.5 * (a_ + b_) for a_, b_ in zip(probs['L_v4'], probs['UNET_L'])]
    for extra in ('UNET_L', 'UNET_P', 'ENS_L'):
        if extra in probs:
            results['pixel'][extra] = {'vs_power_labels': pixel_scores(items, probs[extra], 'yP'),
                                       'vs_LAS_labels': pixel_scores(items, probs[extra], 'yL')}
            print(f"  {extra}: AP vs P {results['pixel'][extra]['vs_power_labels']['ap_pooled']:.3f}  "
                  f"AP vs LAS {results['pixel'][extra]['vs_LAS_labels']['ap_pooled']:.3f}", flush=True)
    probs['U'] = [unsupervised_score(it) for it in items]
    results['pixel']['U_unsupervised'] = {'vs_power_labels': pixel_scores(items, probs['U'], 'yP'),
                                          'vs_LAS_labels': pixel_scores(items, probs['U'], 'yL')}

    # D2: where does the v3-style power model's false area fall?
    d2 = {'false_px': 0, 'on_LAS_positive': 0, 'on_LAS_ignore_class': 0, 'within_100m_of_LAS': 0}
    for it, p in zip(items, probs['P_v3']):
        det = postprocess_v3(p, 0.55, 0, 250, 80.0)
        false = det & (it['dP'] > 100.0) & it['valid']
        d2['false_px'] += int(false.sum())
        d2['on_LAS_positive'] += int((false & (it['yL'] == 1)).sum())
        near_ign = np.zeros(it['shape'], bool)
        for c in IGNORE_CLASSES:
            near_ign |= it['d'][c] <= 15.0
        d2['on_LAS_ignore_class'] += int((false & near_ign & (it['yL'] != 1)).sum())
        dmin = np.min(np.stack([it['d'][c] for c in ALL_CLASSES]), axis=0)
        d2['within_100m_of_LAS'] += int((false & (dmin <= 100.0)).sum())
    base = {'valid_px': 0, 'on_LAS_positive': 0, 'within_100m_of_LAS': 0}
    for it in items:
        dmin = np.min(np.stack([it['d'][c] for c in ALL_CLASSES]), axis=0)
        far = it['valid'] & (it['dP'] > 100.0)
        base['valid_px'] += int(far.sum())
        base['on_LAS_positive'] += int((far & (it['yL'] == 1)).sum())
        base['within_100m_of_LAS'] += int((far & (dmin <= 100.0)).sum())
    d2['baseline_all_valid_px_beyond_100m_of_power'] = base | {
        'on_LAS_positive_frac': base['on_LAS_positive'] / max(base['valid_px'], 1),
        'within_100m_of_LAS_frac': base['within_100m_of_LAS'] / max(base['valid_px'], 1)}
    results['D2_v3_false_area'] = d2 | {k + '_frac': d2[k] / max(d2['false_px'], 1) for k in list(d2)
                                        if k != 'false_px' and isinstance(d2[k], int)}

    # Stage A line outputs
    segs = {}

    def report(tag, out):
        segs[tag] = out
        results['lines'][tag] = line_eval(items, out, refs)
        r = results['lines'][tag]
        print(f"  {tag}: completeness all {r['completeness_all_pos']:.3f} power {r['completeness_power']:.3f} | "
              f"correctness pos {r['correctness_pos']:.3f} power {r['correctness_power']:.3f} | {r['detected_km']} km", flush=True)

    def lines_for(tag, fn):
        print(f'[{now()}] lines {tag}', flush=True)
        out = Parallel(n_jobs=args.jobs, prefer='threads')(delayed(fn)(it, i) for i, it in enumerate(items))
        if tag.endswith('_nfa'):
            segs[tag + '@all'] = out
            # candidates carry their NFA; sweep the significance threshold epsilon
            for eps in EPS_SWEEP:
                sub = [[sg for sg in o if sg['nfa_log10'] < eps] for o in out]
                if eps == 0.0:
                    report(tag, sub)
                else:
                    results['lines'][f'{tag}@eps{eps:g}'] = line_eval(items, sub, refs)
            r = results['lines']
            print('     sweep: ' + ' | '.join(
                f"eps {e:g}: C {r[tag if e == 0 else f'{tag}@eps{e:g}']['completeness_all_pos']:.2f} "
                f"K {r[tag if e == 0 else f'{tag}@eps{e:g}']['correctness_pos']:.2f}" for e in EPS_SWEEP), flush=True)
        else:
            report(tag, out)

    T = lambda it: it['transform']
    lines_for('P_v3_v3post_skeleton', lambda it, i: extract_lines(None, it['valid'], T(it), use_nfa=False,
              mask=postprocess_v3(probs['P_v3'][i], 0.55, 0, 250, 80.0) & it['valid']))
    lines_for('P_v3_threshold_skeleton', lambda it, i: extract_lines(probs['P_v3'][i], it['valid'], T(it), use_nfa=False))
    lines_for('P_v3_nfa', lambda it, i: extract_lines(probs['P_v3'][i], it['valid'], T(it), keep_all=True))
    lines_for('P_v4_nfa', lambda it, i: extract_lines(probs['P_v4'][i], it['valid'], T(it), keep_all=True))
    lines_for('L_v3_threshold_skeleton', lambda it, i: extract_lines(probs['L_v3'][i], it['valid'], T(it), use_nfa=False))
    lines_for('L_v3_nfa', lambda it, i: extract_lines(probs['L_v3'][i], it['valid'], T(it), keep_all=True))
    lines_for('L_v4_threshold_skeleton', lambda it, i: extract_lines(probs['L_v4'][i], it['valid'], T(it), use_nfa=False))
    lines_for('L_v4_nolink_nfa', lambda it, i: extract_lines(probs['L_v4'][i], it['valid'], T(it), link=False, keep_all=True))
    lines_for('L_v4_nfa', lambda it, i: extract_lines(probs['L_v4'][i], it['valid'], T(it), keep_all=True))

    for extra in ('UNET_L', 'ENS_L'):
        if extra in probs:
            lines_for(f'{extra}_threshold_skeleton', lambda it, i, e=extra: extract_lines(probs[e][i], it['valid'], T(it), use_nfa=False))
            lines_for(f'{extra}_nfa', lambda it, i, e=extra: extract_lines(probs[e][i], it['valid'], T(it), keep_all=True))
    if 'UNET_P' in probs:
        lines_for('UNET_P_nfa', lambda it, i: extract_lines(probs['UNET_P'][i], it['valid'], T(it), keep_all=True))
    # unsupervised baseline: rescale robust z to [0, 1] via logistic so the same extractor applies
    lines_for('U_unsupervised_nfa', lambda it, i: extract_lines(1 / (1 + np.exp(-(np.nan_to_num(probs['U'][i]) - 4.0))),
                                                                it['valid'], T(it), keep_all=True))

    # Stage B on high-recall L_v4 candidates (eps = 8), with the power-target model's OOF probability as context
    print(f'[{now()}] Stage B', flush=True)
    cand = [[sg for sg in o if sg['nfa_log10'] < STAGE_B_EPS] for o in segs['L_v4_nfa@all']]
    segs['stage_b_candidates'] = cand
    sb, rows = stage_b(items, cand, probs['L_v4'], extra_probs={'pP_v4': probs['P_v4']})
    results['stage_b'] = sb | {'candidates': f'L_v4_nfa with log10 NFA < {STAGE_B_EPS:g}'}
    pp_of = {(r['aid'], r['idx']): r for r in rows}
    for th in (None, 0.3, 0.5, 0.7, 0.8, 0.9):
        def is_power(r):
            return r is not None and (r['pred'] == 'power' if th is None else r['p_power'] >= th)
        power_segs = [[sg for j, sg in enumerate(cand[i]) if is_power(pp_of.get((it['aid'], j)))]
                      for i, it in enumerate(items)]
        tag = 'StageB_power_argmax' if th is None else f'StageB_power@p{th:g}'
        results['lines'][tag] = line_eval(items, power_segs, refs)
        r = results['lines'][tag]
        print(f"  {tag}: completeness {r['completeness_power']:.3f} (hv {r['completeness_power_hv']:.3f}) "
              f"correctness {r['correctness_power']:.3f} | {r['detected_km']} km", flush=True)

    for tag, r in results['lines'].items():
        if 'per_aoi' in r:
            r['aoi_bootstrap_95ci'] = aoi_bootstrap(r['per_aoi'])

    # outputs
    gdir = OUT_DIR / 'segments'
    gdir.mkdir(exist_ok=True)
    rowmap = {(r['aid'], r['idx']): r for r in rows}
    for it, sl in zip(items, segs['stage_b_candidates']):
        feats = []
        for j, s in enumerate(sl):
            r = rowmap.get((it['aid'], j), {})
            feats.append({'type': 'Feature', 'geometry': mapping(s['geom']),
                          'properties': {'nfa_log10': s['nfa_log10'], 'width_m': s['width_m'],
                                         'truth': r.get('y'), 'pred': r.get('pred'), 'p_power': r.get('p_power')}})
        save(gdir / f"{it['aid']}_stageB_epsg3301.geojson", {'type': 'FeatureCollection', 'features': feats})
    save(OUT_DIR / 'stage_b_segments.json', rows)
    results.update({
        'created_utc': now(), 'python_source_commit': commit(), 'runtime_s': round(time.time() - t0, 1),
        'cohort': str(args.cohort), 'aois': [it['aid'] for it in items],
        'folds': {it['aid']: it['fold'] for it in items},
        'feature_names_v3': n3, 'feature_names_v4_added': n4,
        'line_tolerance_m': {CLASSES[c]: v for c, v in TOL.items()},
        'line_extraction': {'hysteresis': [0.4, 0.6], 'taus': TAUS, 'max_width_m': 150.0, 'gap_link_m': 100.0,
                            'gap_link_angle_deg': 30.0, 'nfa_epsilon': 0.0, 'n_tests': 'H*W * 16 orientations * len(taus)',
                            'sample_step_m': 20.0, 'flank_offset': 'half-width + 20 m (max 80 m)'},
    })
    save(OUT_DIR / 'results_v4.json', results)
    print(f'[{now()}] done in {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--cohort', default=str(Path(__file__).resolve().parent.parent / 'runs' / 'corridor-v3' / 'cohort-dev29.json'))
    p.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    {'run': run}[a.cmd](a)


if __name__ == '__main__':
    main()
