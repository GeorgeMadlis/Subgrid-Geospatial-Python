"""Pixel-wise power-line corridor detection: train on one AOI, freeze, test once on another.

Inputs per AOI (from subgrid.corridor_data and subgrid.sentinel1): s2.tif, SCL.tif,
worldcover.tif, osm/overpass_power.json, axis.geojson and a Sentinel-1 composite
products.tif on the same 10 m EPSG:3301 grid.

Labels are weak: buffered OSM power lines (and, if requested, the provisional manual
axis). They are not independently verified corridor polygons.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, mapping, shape, box
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from subgrid.corridor_data import TO_LL, TO_M, voltage_kv

ROOT = Path(__file__).resolve().parent.parent
POS_HALF_WIDTH = 15.0      # m: pixel centre within this distance of a reference line = corridor
IGNORE_TO = 45.0           # m: uncertain edge band, excluded from training and pixel metrics
UNLINKED_TOWER_IGNORE = 30.0
MINOR_LINE_IGNORE = 15.0
GROUPS = ['S2 spectral', 'S1 radar', 'Spatial context', 'Land cover']
FEATURE_SETS = {'S2': ['S2 spectral'], 'S1': ['S1 radar'], 'S2+S1': ['S2 spectral', 'S1 radar'],
                'S2+S1+context': ['S2 spectral', 'S1 radar', 'Spatial context'],
                'S2+S1+context+landcover': GROUPS}


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=float) + '\n')


# ---------- layers and features ----------

def nan_gaussian(x, sigma):
    w = np.isfinite(x)
    num = ndimage.gaussian_filter(np.where(w, x, 0.0), sigma, mode='reflect')
    den = ndimage.gaussian_filter(w.astype(float), sigma, mode='reflect')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 1e-6, num / den, np.nan)


def local_contrast(x, sigma):
    m = nan_gaussian(x, sigma); v = nan_gaussian(x * x, sigma) - m * m
    return (x - m) / np.sqrt(np.maximum(v, 1e-12))


def line_kernels(half_length=7, centre=1.5, flank=(3.5, 6.5), angles=range(0, 180, 15)):
    """Oriented centre-minus-flanks kernels: positive response = line brighter than both sides."""
    r = int(np.ceil(max(half_length, flank[1]) + 1)); dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    out = []
    for a in angles:
        t = np.radians(a); u = dx * np.cos(t) - dy * np.sin(t); v = dx * np.sin(t) + dy * np.cos(t)
        inside = np.abs(u) <= half_length
        c = inside & (np.abs(v) <= centre); f = inside & (np.abs(v) >= flank[0]) & (np.abs(v) <= flank[1])
        out.append(c / c.sum() - f / f.sum())
    return out


def line_filter(x, kernels):
    filled = np.where(np.isfinite(x), x, np.nanmedian(x))
    resp = np.stack([ndimage.convolve(filled, k, mode='reflect') for k in kernels])
    return resp.max(axis=0), resp.min(axis=0)


def load_aoi(run, s1_products):
    run = Path(run); m = load(run / 'manifest.json')
    with rasterio.open(run / 's2.tif') as src:
        dn = src.read().astype(float); names = list(src.descriptions); transform = src.transform; crs = src.crs
    off = m['layers']['sentinel2']['boa_offset']
    refl = {n: np.where(dn[i] > 0, (dn[i] + off) / 10000.0, np.nan) for i, n in enumerate(names)}
    with rasterio.open(run / 'SCL.tif') as src: scl = src.read(1)
    with rasterio.open(run / 'worldcover.tif') as src: wc = src.read(1)
    with rasterio.open(s1_products) as src:
        if src.transform != transform or src.shape != scl.shape: raise ValueError('Sentinel-1 composite is not on the AOI grid')
        s1 = {d: src.read(i + 1).astype(float) for i, d in enumerate(src.descriptions)}
    valid = np.isin(scl, [4, 5, 6, 7]) & np.all([np.isfinite(v) for v in refl.values()], axis=0) & np.isfinite(s1['vh_db'])
    return {'run': run, 'manifest': m, 'refl': refl, 'scl': scl, 'wc': wc, 's1': s1, 'valid': valid,
            'transform': transform, 'crs': crs, 'shape': scl.shape, 's1_path': str(s1_products)}


def build_features(a):
    r, s1, wc = a['refl'], a['s1'], a['wc']
    def nd(p, q): return (r[p] - r[q]) / (r[p] + r[q] + 1e-9)
    f, g = {}, {}
    def add(name, arr, group): f[name] = arr.astype('float32'); g[name] = group
    for b in ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']: add(b, r[b], 'S2 spectral')
    idx = {'NDVI': nd('B08', 'B04'), 'NDMI': nd('B8A', 'B11'), 'NBR': nd('B08', 'B12'), 'NDRE': nd('B8A', 'B05'), 'NDWI': nd('B03', 'B08')}
    for k, v in idx.items(): add(k, v, 'S2 spectral')
    add('VH_dB', s1['vh_db'], 'S1 radar'); add('VV_dB', s1['vv_db'], 'S1 radar'); add('VH_minus_VV_dB', s1['vh_db'] - s1['vv_db'], 'S1 radar')
    add('VH_localcontrast_s20', s1['vh_local_contrast'], 'S1 radar'); add('VVVH_localcontrast_s20', s1['vv_vh_local_contrast'], 'S1 radar')
    kern = line_kernels()
    for name, base in [('NDVI', idx['NDVI']), ('B08', r['B08']), ('B11', r['B11']), ('VH', s1['vh_db'])]:
        for s in (3, 10): add(f'{name}_lc_s{s}', local_contrast(base, s), 'Spatial context')
    for name, base in [('NDVI', idx['NDVI']), ('B11', r['B11']), ('VH', s1['vh_db'])]:
        hi, lo = line_filter(base, kern); add(f'{name}_line_max', hi, 'Spatial context'); add(f'{name}_line_min', lo, 'Spatial context')
    for name, base in [('NDVI', idx['NDVI']), ('VH', s1['vh_db'])]:
        m = ndimage.uniform_filter(np.nan_to_num(base, nan=np.nanmedian(base)), 3); m2 = ndimage.uniform_filter(np.nan_to_num(base, nan=np.nanmedian(base)) ** 2, 3)
        add(f'{name}_std3x3', np.sqrt(np.maximum(m2 - m * m, 0)), 'Spatial context')
    known = wc > 0
    for name, classes in [('tree', [10]), ('shrub_grass', [20, 30]), ('cropland', [40]), ('built', [50]), ('water_wetland', [80, 90])]:
        add(f'WC_{name}_frac_s5', nan_gaussian(np.where(known, np.isin(wc, classes).astype(float), np.nan), 5), 'Land cover')
    add('WC_tree_frac_s15', nan_gaussian(np.where(known, (wc == 10).astype(float), np.nan), 15), 'Land cover')
    names = list(f)
    return names, g, np.stack([f[n] for n in names], axis=-1)


# ---------- weak labels from OSM ----------

def pixel_points(a):
    h, w = a['shape']; t = a['transform']; rows, cols = np.mgrid[0:h, 0:w]
    xs = t.c + (cols + 0.5) * t.a; ys = t.f + (rows + 0.5) * t.e
    return shapely.points(xs.ravel(), ys.ravel())


def osm_reference(a, min_kv=35.0):
    raw = load(a['run'] / 'osm' / 'overpass_power.json')
    nodes = {e['id']: e for e in raw['elements'] if e['type'] == 'node'}
    ref, minor, member = [], [], set()
    for w in (e for e in raw['elements'] if e['type'] == 'way'):
        pts = [TO_M(nodes[n]['lon'], nodes[n]['lat']) for n in w['nodes'] if n in nodes]
        member.update(w['nodes'])
        if len(pts) < 2: continue
        tags = w.get('tags', {}); kv = voltage_kv(tags)
        target = ref if tags.get('power') == 'line' and (kv is None or kv >= min_kv) else minor
        target.append({'osm_way_id': w['id'], 'power': tags.get('power'), 'voltage_kv': kv, 'name': tags.get('name'), 'geom': LineString(pts)})
    aoi = box(*a['manifest']['aoi_bounds'])
    towers = [TO_M(n['lon'], n['lat']) for n in nodes.values() if n.get('tags', {}).get('power') in ('tower', 'pole') and n['id'] not in member]
    towers = [p for p in towers if aoi.buffer(UNLINKED_TOWER_IGNORE).contains(shapely.Point(p))]
    return ref, minor, towers


def labels(a, use_axis, ignore_to=IGNORE_TO):
    pts = pixel_points(a); h, w = a['shape']
    ref, minor, towers = osm_reference(a)
    geoms = [r['geom'] for r in ref]
    if use_axis:
        axis = shape(load(a['run'] / 'axis.geojson')['features'][0]['geometry'])
        geoms.append(shapely.transform(axis, lambda c: np.column_stack(TO_M(c[:, 0], c[:, 1]))))
    reference = shapely.union_all(geoms)
    d = shapely.distance(pts, reference).reshape(h, w)
    y = np.zeros((h, w), np.int8); y[d <= ignore_to] = -1; y[d <= POS_HALF_WIDTH] = 1
    if minor: y[(shapely.distance(pts, shapely.union_all([m['geom'] for m in minor])).reshape(h, w) <= MINOR_LINE_IGNORE) & (y == 0)] = -1
    if towers: y[(shapely.distance(pts, shapely.multipoints(towers)).reshape(h, w) <= UNLINKED_TOWER_IGNORE) & (y == 0)] = -1
    y[~a['valid']] = -1
    info = {'reference_ways': [{k: v for k, v in r.items() if k != 'geom'} | {'length_in_aoi_m': round(r['geom'].intersection(box(*a['manifest']['aoi_bounds'])).length, 1)} for r in ref],
            'ignore_to_m': ignore_to, 'minor_ways_ignored': len(minor), 'unlinked_towers_poles_ignored': len(towers), 'provisional_axis_in_positive_label': use_axis,
            'pixels': {'positive': int((y == 1).sum()), 'negative': int((y == 0).sum()), 'ignored': int((y == -1).sum()), 'invalid': int((~a['valid']).sum())}}
    return y, d, reference, info


def transport(a):
    raw = load(a['run'] / 'osm' / 'overpass_transport.json'); out = []
    for e in raw['elements']:
        if e['type'] == 'way' and len(e.get('geometry', [])) > 1:
            out.append(LineString([TO_M(p['lon'], p['lat']) for p in e['geometry']]))
    return shapely.union_all(out) if out else None


# ---------- models ----------

def hgb(lr=0.1, leaves=31, min_leaf=20, l2=1.0, iters=200, seed=0):
    return HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_leaf, l2_regularization=l2,
                                          max_iter=iters, early_stopping=False, class_weight='balanced', random_state=seed)
def rf(seed=0):
    return make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features='sqrt',
                                                                               class_weight='balanced_subsample', n_jobs=-1, random_state=seed))
def logreg():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
MODELS = {'HGB': hgb, 'RandomForest': rf, 'LogisticRegression': logreg}


def strip_folds(shape_, n=4, buffer_px=10):
    """Column strips; training pixels within buffer_px columns of the validation strip are dropped."""
    h, w = shape_; edges = np.linspace(0, w, n + 1).round().astype(int); cols = np.broadcast_to(np.arange(w), (h, w)); folds = []
    for k in range(n):
        val = (cols >= edges[k]) & (cols < edges[k + 1])
        train = (cols < edges[k] - buffer_px) | (cols >= edges[k + 1] + buffer_px)
        folds.append((train, val))
    return folds


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])); return float(th[i]), float(f1[i])


def remove_small(mask, min_px):
    if min_px <= 1: return mask
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, lab, range(1, n + 1)); keep = np.zeros(n + 1, bool); keep[1:] = sizes >= min_px
    return keep[lab]


def pixel_metrics(y, score, det):
    m = y >= 0; yt, s, dd = y[m] == 1, score[m], det[m]
    tp = int((yt & dd).sum()); fp = int((~yt & dd).sum()); fn = int((yt & ~dd).sum()); tn = int((~yt & ~dd).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {'average_precision': float(average_precision_score(yt, s)), 'roc_auc': float(roc_auc_score(yt, s)),
            'precision': p, 'recall': r, 'f1': 2 * p * r / max(p + r, 1e-12), 'iou': tp / max(tp + fp + fn, 1),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'positive_rate': float(yt.mean())}


def line_metrics(a, reference, det, dist, tol=POS_HALF_WIDTH, step=10.0, transport_geom=None, zones=(IGNORE_TO,)):
    """Length recall along the reference lines and area precision of detections."""
    aoi = box(*a['manifest']['aoi_bounds']); ref = reference.intersection(aoi)
    lines = list(ref.geoms) if hasattr(ref, 'geoms') else [ref]
    samples = [l.interpolate(s) for l in lines if l.length > 0 for s in np.arange(step / 2, l.length, step)]
    t = a['transform']; h, w = a['shape']; rows, cols = np.nonzero(det)
    det_pts = shapely.points(t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e)
    tree = shapely.STRtree(det_pts); hit = []
    for p in samples:
        r_, c_ = int((p.y - t.f) / t.e), int((p.x - t.c) / t.a)
        if not (0 <= r_ < h and 0 <= c_ < w and a['valid'][r_, c_]): continue
        hit.append(len(tree.query(p, predicate='dwithin', distance=tol)) > 0)
    near = dist[det] <= IGNORE_TO
    out = {'line_length_recall': float(np.mean(hit)) if hit else None, 'line_samples': len(hit), 'tolerance_m': tol,
           'detected_pixels': int(det.sum()), 'detected_area_ha': float(det.sum() * 0.01)}
    for z in zones: out[f'area_precision_within_{int(z)}m'] = float((dist[det] <= z).mean()) if det.any() else None
    if transport_geom is not None and det.any():
        dt = shapely.distance(det_pts, transport_geom); out['false_area_fraction_near_roads_rail_20m'] = float(((dt <= 20) & ~near).sum() / max((~near).sum(), 1))
    lab, n = ndimage.label(det, structure=np.ones((3, 3)))
    if n:
        hits = ndimage.maximum(dist <= IGNORE_TO, lab, range(1, n + 1))
        out.update({'components': int(n), 'components_touching_reference_45m': int(np.sum(hits))})
    return out


def block_bootstrap(y, score, det, shape_, fn, n_boot=1000, blocks=(3, 4), seed=0):
    h, w = shape_; rb = np.minimum(np.arange(h) * blocks[0] // h, blocks[0] - 1); cb = np.minimum(np.arange(w) * blocks[1] // w, blocks[1] - 1)
    bid = (rb[:, None] * blocks[1] + cb[None, :]); nb = blocks[0] * blocks[1]; rng = np.random.default_rng(seed)
    idx = [np.flatnonzero((bid == b).ravel() & (y.ravel() >= 0)) for b in range(nb)]; vals = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[b] for b in rng.integers(0, nb, nb)])
        yy = y.ravel()[sel]
        if yy.min() == yy.max(): continue
        vals.append(fn(yy[None, :], score.ravel()[sel][None, :], det.ravel()[sel][None, :]))
    vals = np.array(vals)
    return {k: [float(np.percentile(vals[:, i], 2.5)), float(np.percentile(vals[:, i], 97.5))] for i, k in enumerate(['average_precision', 'f1', 'precision', 'recall', 'iou'])}, len(vals)


def boot_fn(y, s, d):
    m = pixel_metrics(y, s, d); return [m['average_precision'], m['f1'], m['precision'], m['recall'], m['iou']]


# ---------- experiment ----------

def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); fig = out / 'figures'; fig.mkdir(exist_ok=True)
    t0 = time.time(); log = {'command': 'python -m subgrid.corridor_ml ' + ' '.join(sys.argv[1:]), 'started_utc': now(),
                             'python_source_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                             'python_source_dirty': bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.strip())}
    import sklearn, scipy; log['software'] = {'python': sys.version.split()[0], 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'scipy': scipy.__version__, 'rasterio': rasterio.__version__, 'shapely': shapely.__version__}

    # ---- training AOI only ----
    A = load_aoi(args.train_run, args.train_s1)
    names, groups, XA = build_features(A)
    yA, dA, refA, infoA = labels(A, use_axis=not args.no_axis)
    yA_osm, _, _, info_osm = labels(A, use_axis=False)
    folds = strip_folds(A['shape'], args.folds, args.buffer_px)
    def cols_for(fs): return [i for i, n in enumerate(names) if groups[n] in FEATURE_SETS[fs]]
    def cv(model_fn, cols, y=yA, keep_models=False):
        oof = np.full(A['shape'], np.nan); per_fold = []; models = []
        for tr, va in folds:
            trm = tr & (y >= 0); vam = va & (y >= 0)
            mdl = model_fn(); mdl.fit(XA[trm][:, cols], y[trm])
            p = mdl.predict_proba(XA[va][:, cols])[:, 1]; oof[va] = p
            per_fold.append(float(average_precision_score(y[vam] == 1, oof[vam]))); models.append(mdl if keep_models else None)
        return oof, per_fold, models

    # 1. Feature-set x model comparison (default parameters).
    comparison = {}
    for fs in FEATURE_SETS:
        for mn, fn in MODELS.items():
            _, pf, _ = cv(fn, cols_for(fs)); comparison[f'{mn}|{fs}'] = {'model': mn, 'feature_set': fs, 'fold_ap': pf, 'mean_ap': float(np.mean(pf))}
            print('CV', mn, fs, round(np.mean(pf), 3), flush=True)
    fs_sel = max(FEATURE_SETS, key=lambda fs: comparison[f'HGB|{fs}']['mean_ap']); cols = cols_for(fs_sel)

    # 2. HGB hyperparameters and iteration count, with staged training curves.
    grid = [dict(lr=lr, leaves=lv, min_leaf=ml) for lr in (0.05, 0.1) for lv in (15, 31) for ml in (20, 100)]
    stages = np.arange(10, args.max_iter + 1, 10); tuning = []
    for cfg in grid:
        curves = {'train_logloss': [], 'val_logloss': [], 'val_ap': []}
        for tr, va in folds:
            trm = tr & (yA >= 0); vam = va & (yA >= 0)
            mdl = hgb(**cfg, iters=args.max_iter).fit(XA[trm][:, cols], yA[trm])
            sv = list(mdl.staged_predict_proba(XA[vam][:, cols])); st = list(mdl.staged_predict_proba(XA[trm][:, cols][::5]))
            yv, yt = yA[vam] == 1, yA[trm][::5] == 1
            curves['val_ap'].append([float(average_precision_score(yv, sv[s - 1][:, 1])) for s in stages])
            curves['val_logloss'].append([float(log_loss(yv, sv[s - 1][:, 1], labels=[0, 1])) for s in stages])
            curves['train_logloss'].append([float(log_loss(yt, st[s - 1][:, 1], labels=[0, 1])) for s in stages])
        mean_ap = np.mean(curves['val_ap'], axis=0); k = int(np.argmax(mean_ap))
        tuning.append({'config': cfg, 'best_iter': int(stages[k]), 'best_mean_ap': float(mean_ap[k]), 'fold_ap_at_best': [c[k] for c in curves['val_ap']], 'curves': curves})
        print('tune', cfg, stages[k], round(mean_ap[k], 3), flush=True)
    best = max(tuning, key=lambda t: t['best_mean_ap']); cfg = best['config']; n_iter = best['best_iter']
    final_fn = lambda: hgb(**cfg, iters=n_iter)

    # 3. Out-of-fold predictions, threshold and minimum component size chosen on the training AOI only.
    oofA, pfA, fold_models = cv(final_fn, cols, keep_models=True)
    lab = yA >= 0; candidates = []
    for th in np.unique(np.round(np.quantile(oofA[lab], np.linspace(0.80, 0.995, 40)), 4)):
        for mp in (1, 10, 25, 50):
            det = remove_small(oofA >= th, mp); m = pixel_metrics(yA, oofA, det); candidates.append((m['f1'], float(th), mp))
    f1_best, threshold, min_px = max(candidates)
    detA = remove_small(oofA >= threshold, min_px)
    cv_metrics = pixel_metrics(yA, oofA, detA) | line_metrics(A, refA, detA, dA, transport_geom=transport(A))

    # Learning curve (subsampled training pixels within each fold).
    rng = np.random.default_rng(0); learning = {}
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        aps = []
        for tr, va in folds:
            idx = np.flatnonzero((tr & (yA >= 0)).ravel()); idx = rng.choice(idx, max(int(len(idx) * frac), 200), replace=False)
            mdl = final_fn().fit(XA.reshape(-1, XA.shape[-1])[idx][:, cols], yA.ravel()[idx])
            vam = va & (yA >= 0); aps.append(float(average_precision_score(yA[vam] == 1, mdl.predict_proba(XA[vam][:, cols])[:, 1])))
        learning[str(frac)] = {'fold_ap': aps}
    # Grouped and single-feature permutation importance on validation strips.
    rng = np.random.default_rng(1); perm_cv = {g: [] for g in GROUPS if any(groups[names[c]] == g for c in cols)}; perm_feat = {names[c]: [] for c in cols}
    for (tr, va), mdl in zip(folds, fold_models):
        vam = va & (yA >= 0); Xv = XA[vam][:, cols]; yv = yA[vam] == 1; base = average_precision_score(yv, mdl.predict_proba(Xv)[:, 1])
        for g in perm_cv:
            Xp = Xv.copy(); gi = [j for j, c in enumerate(cols) if groups[names[c]] == g]; perm = rng.permutation(len(Xp)); Xp[:, gi] = Xp[perm][:, gi]
            perm_cv[g].append(float(base - average_precision_score(yv, mdl.predict_proba(Xp)[:, 1])))
        for j, c in enumerate(cols):
            Xp = Xv.copy(); Xp[:, j] = Xp[rng.permutation(len(Xp)), j]; perm_feat[names[c]].append(float(base - average_precision_score(yv, mdl.predict_proba(Xp)[:, 1])))

    # Baseline scores (no learning) evaluated on the same OOF footing.
    def baseline_scores(a, X):
        return {'S1 VH local contrast (negated)': -X[..., names.index('VH_localcontrast_s20')],
                'Random (M0)': np.random.default_rng(42).random(a['shape'])}
    base_train = {}
    for bn, s in baseline_scores(A, XA).items():
        th, f1 = best_f1_threshold(yA[lab] == 1, s[lab]); base_train[bn] = {'threshold': th, 'f1_train': f1, 'ap_train': float(average_precision_score(yA[lab] == 1, s[lab]))}

    # 4. Freeze the protocol on all training pixels before reading the test AOI.
    trm = yA >= 0; final = final_fn().fit(XA[trm][:, cols], yA[trm])
    alt = {mn: MODELS[mn]().fit(XA[trm][:, cols], yA[trm]) for mn in ('RandomForest', 'LogisticRegression')}
    std_mu, std_sd = np.nanmean(XA[A['valid']], axis=0), np.nanstd(XA[A['valid']], axis=0) + 1e-9
    XA_z = (XA - std_mu) / std_sd; final_z = final_fn().fit(XA_z[trm][:, cols], yA[trm])
    protocol = {'frozen_utc': now(), 'train_run': str(A['run']), 'train_s1': A['s1_path'], 'feature_set': fs_sel, 'features': [names[c] for c in cols],
                'model': 'HistGradientBoostingClassifier', 'hyperparameters': cfg | {'max_iter': n_iter, 'l2_regularization': 1.0, 'class_weight': 'balanced'},
                'threshold': threshold, 'min_component_px': min_px, 'label_rule': {'positive_half_width_m': POS_HALF_WIDTH, 'ignore_to_m': IGNORE_TO,
                'unlinked_tower_ignore_m': UNLINKED_TOWER_IGNORE, 'minor_line_ignore_m': MINOR_LINE_IGNORE, 'reference': 'OSM power=line >=35 kV (+ provisional axis in training AOI)' if not args.no_axis else 'OSM power=line >=35 kV'},
                'primary_test_metrics': ['average_precision', 'f1', 'line_length_recall', 'area_precision_within_45m'],
                'secondary_models_reported_post_hoc': list(alt) + ['HGB on per-AOI standardised features', 'baselines'],
                'train_hash_inputs': {p.name: sha(p) for p in [A['run'] / 's2.tif', A['run'] / 'worldcover.tif', A['run'] / 'osm' / 'overpass_power.json', Path(A['s1_path'])]}}
    save(out / 'protocol_frozen.json', protocol)
    print('FROZEN', fs_sel, cfg, n_iter, threshold, min_px, flush=True)

    # ---- test AOI: one assessment with the frozen protocol ----
    B = load_aoi(args.test_run, args.test_s1)
    namesB, _, XB = build_features(B); assert namesB == names
    yB, dB, refB, infoB = labels(B, use_axis=False)
    trB = transport(B)
    pB = final.predict_proba(XB.reshape(-1, XB.shape[-1])[:, cols])[:, 1].reshape(B['shape']); pB[~B['valid']] = np.nan
    detB = remove_small(np.nan_to_num(pB) >= threshold, min_px)
    test = {'HGB (frozen primary)': pixel_metrics(yB, np.nan_to_num(pB), detB) | line_metrics(B, refB, detB, dB, transport_geom=trB)}
    test['HGB (frozen primary)']['bootstrap_95ci'], nboot = block_bootstrap(yB, np.nan_to_num(pB), detB, B['shape'], boot_fn)
    for tol in (30.0, 45.0): test['HGB (frozen primary)'][f'line_length_recall_tol{int(tol)}'] = line_metrics(B, refB, detB, dB, tol=tol)['line_length_recall']
    post = {}
    for mn, mdl in alt.items():
        p = mdl.predict_proba(XB.reshape(-1, XB.shape[-1])[:, cols])[:, 1].reshape(B['shape'])
        oof_alt, _, _ = cv(MODELS[mn], cols); th, _ = best_f1_threshold(yA[lab] == 1, oof_alt[lab])
        d = remove_small(p >= th, min_px); post[mn] = pixel_metrics(yB, p, d) | line_metrics(B, refB, d, dB) | {'threshold_from_train_oof': th}
    XB_z = (XB - np.nanmean(XB[B['valid']], axis=0)) / (np.nanstd(XB[B['valid']], axis=0) + 1e-9)
    pz = final_z.predict_proba(XB_z.reshape(-1, XB.shape[-1])[:, cols])[:, 1].reshape(B['shape'])
    oof_z = np.full(A['shape'], np.nan)
    for tr, va in folds:
        m_ = final_fn().fit(XA_z[tr & (yA >= 0)][:, cols], yA[tr & (yA >= 0)]); oof_z[va] = m_.predict_proba(XA_z[va][:, cols])[:, 1]
    thz, _ = best_f1_threshold(yA[lab] == 1, oof_z[lab]); dz = remove_small(pz >= thz, min_px)
    post['HGB, per-AOI standardised features'] = pixel_metrics(yB, pz, dz) | line_metrics(B, refB, dz, dB) | {'threshold_from_train_oof': thz}
    for bn, s in baseline_scores(B, XB).items():
        s = np.where(B['valid'], s, np.nanmin(s)); d = remove_small(s >= base_train[bn]['threshold'], min_px)
        post[bn] = pixel_metrics(yB, s, d) | line_metrics(B, refB, d, dB)
    # Post hoc, descriptive: grouped permutation importance on the test AOI.
    perm_test = {}; vm = yB >= 0; Xv = XB[vm][:, cols]; yv = yB[vm] == 1; base = average_precision_score(yv, final.predict_proba(Xv)[:, 1])
    for g in perm_cv:
        vals = []
        for rep in range(3):
            Xp = Xv.copy(); gi = [j for j, c in enumerate(cols) if groups[names[c]] == g]; Xp[:, gi] = Xp[rng.permutation(len(Xp))][:, gi]
            vals.append(float(base - average_precision_score(yv, final.predict_proba(Xp)[:, 1])))
        perm_test[g] = vals
    # Domain shift: standardised mean difference of each feature (test - train) over valid pixels.
    smd = {n: float((np.nanmean(XB[..., i][B['valid']]) - np.nanmean(XA[..., i][A['valid']])) / (np.nanstd(XA[..., i][A['valid']]) + 1e-9)) for i, n in enumerate(names)}

    # ---- outputs ----
    for tag, a, p, det, y in [('train_parnu_oof', A, oofA, detA, yA), ('test_alutaguse', B, pB, detB, yB)]:
        prof = dict(driver='GTiff', height=a['shape'][0], width=a['shape'][1], count=1, crs='EPSG:3301', transform=a['transform'], compress='deflate')
        with rasterio.open(out / f'{tag}_probability.tif', 'w', dtype='float32', nodata=np.nan, **prof) as dst: dst.write(p.astype('float32'), 1)
        with rasterio.open(out / f'{tag}_labels.tif', 'w', dtype='int8', nodata=-2, **prof) as dst: dst.write(y, 1)
        feats = [{'type': 'Feature', 'geometry': mapping(shapely.transform(shape(geom), lambda c: np.column_stack(TO_LL(c[:, 0], c[:, 1])))), 'properties': {'class': 'detected corridor', 'threshold': threshold}}
                 for geom, v in rasterio.features.shapes(det.astype('uint8'), mask=det, transform=a['transform']) if v == 1]
        save(out / f'{tag}_detections.geojson', {'type': 'FeatureCollection', 'features': feats, 'note': 'Contours of thresholded model probability; not verified corridor boundaries.'})
    results = {'log': log | {'runtime_s': round(time.time() - t0, 1)}, 'protocol': protocol,
               'train': {'labels': infoA, 'labels_osm_only': info_osm, 'folds': args.folds, 'buffer_px': args.buffer_px,
                         'feature_groups': {g: [n for n in names if groups[n] == g] for g in GROUPS},
                         'comparison': comparison, 'feature_set_selected': fs_sel,
                         'tuning': [{k: v for k, v in t.items() if k != 'curves'} for t in tuning], 'stages': stages.tolist(),
                         'selected_curves': best['curves'], 'cv_fold_ap_final': pfA, 'cv_metrics': cv_metrics, 'f1_selection': f1_best,
                         'learning_curve': learning, 'permutation_importance_groups': perm_cv, 'permutation_importance_features': perm_feat, 'baselines': base_train},
               'test': {'labels': infoB, 'frozen': test, 'post_hoc': post, 'bootstrap_resamples': nboot, 'permutation_importance_groups_post_hoc': perm_test, 'domain_shift_smd': smd}}
    save(out / 'results.json', results)
    np.savez_compressed(out / 'arrays.npz', oofA=oofA, yA=yA, pB=pB, yB=yB, detA=detA, detB=detB, pz=pz)
    print(json.dumps({'cv': {k: cv_metrics[k] for k in ['average_precision', 'f1', 'line_length_recall']},
                      'test': {k: test['HGB (frozen primary)'][k] for k in ['average_precision', 'f1', 'precision', 'recall', 'iou', 'line_length_recall', 'area_precision_within_45m']}}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train-run', required=True); p.add_argument('--train-s1', required=True)
    p.add_argument('--test-run', required=True); p.add_argument('--test-s1', required=True)
    p.add_argument('--out', required=True); p.add_argument('--folds', type=int, default=4); p.add_argument('--buffer-px', type=int, default=10)
    p.add_argument('--max-iter', type=int, default=300); p.add_argument('--no-axis', action='store_true', help='Use OSM only for training labels')
    run(p.parse_args())


if __name__ == '__main__': main()
