"""Evaluate MOSS-Lite road maps as LAS detectors on every AOI, with a power-span length filter and
Sentinel-1 statistics along the detected objects.

Steps (all scores are agreement with ETAK/OSM references, not field truth):

1. Span spacing from OSM: distances between directly consecutive power=tower/pole nodes of OSM
   power ways, by voltage class, estimated on the development AOIs only.
2. LAS objects: v5 ridge-NMS centrelines + a-contrario test (eps = 0, unchanged thresholds) on the
   MOSS 10 m maximum map (primary), the 10 m mean map, and, for comparison, the v5 seed-mean
   UNET_L map where it exists. Segments are chained through junctions by good continuation.
3. Length filter: keep a segment when its chain is at least L_min = (N - 1) * s long, with
   N = 5 supports and s the mean span (pooled, high-voltage and low/medium-voltage variants).
4. Metrics with the v4/v5 line evaluation, per split, with and without the filter, plus a sweep.
5. Sentinel-1 RTC (2025-06..08 temporal mean): profiles along each object, bright-point counts and
   corridor contrast; distributions by reference class; and a direct check at OSM support positions
   against mid-span points.
6. Exploratory object classifier (power vs other) trained on development objects only and scored on
   the south-east and v5-test AOIs.

Usage:
  python -m subgrid.moss_las_eval run [--jobs 6]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
from joblib import Parallel, delayed
from scipy import ndimage, stats
from shapely.geometry import LineString, Point, box, shape

from subgrid.corridor_data import TO_M, commit, load, now, save, voltage_kv
from subgrid.linear_v4 import (CLASSES, RES, _end_dir, aoi_bootstrap, line_eval, ref_samples, sample_class)
from subgrid.linear_v4_data import ALL_CLASSES
from subgrid.linear_v5 import extract_nms, line_eval_tiles

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'runs' / 'moss-las'
MOSS = OUT / 'moss'
FIG = OUT / 'figures'
N_SUPPORTS = 5
SWEEP = (0, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000)
SPLITS = ('dev', 'test_se', 'test_v5')
S1_STEP = 5.0


# ---------- items ----------

def load_item(a):
    aid = a['aoi_id']
    lab = np.load(Path(a['labels']) / f'{aid}.npz')
    t = np.array(a['transform'])
    shp = tuple(a['shape'])
    cache = {'dev': ROOT / 'runs' / 'linear-v4' / 'cache' / f'{aid}.npz',
             'test_v5': ROOT / 'runs' / 'linear-v5' / 'test_cache' / f'{aid}.npz'}.get(a['split'])
    if cache is not None and cache.exists():
        valid = np.load(cache)['valid']
    else:
        with rasterio.open(Path(a['dir']) / 'SCL.tif') as src:
            valid = src.read(1) > 0
    it = {'aid': aid, 'split': a['split'], 'transform': t, 'shape': shp, 'bounds': tuple(a['bounds']),
          'd': {c: lab[f'd{c}'].astype('float32') for c in ALL_CLASSES}, 'yL': lab['y'], 'clsL': lab['cls'],
          'ref': load(Path(a['labels']) / f'{aid}_reference_epsg3301.geojson')['features'], 'dir': a['dir']}
    maps = {}
    md = MOSS / aid
    for k in ('max', 'mean'):
        p = md / f'moss_p10_{k}.tif'
        if p.exists():
            with rasterio.open(p) as src:
                maps[f'MOSS_{k}'] = src.read(1)
    if 'MOSS_max' in maps:
        valid = valid & np.isfinite(maps['MOSS_max'])
    if a['split'] == 'dev':
        maps['V5_LAS'] = np.mean([np.load(ROOT / 'runs' / 'linear-v5' / 'oof' / f'UNET_L_s{s}_L.npz')[aid]
                                  for s in range(3)], 0)
    elif a['split'] == 'test_v5':
        maps['V5_LAS'] = np.load(ROOT / 'runs' / 'linear-v5' / 'test_pred' / 'v5_maps_used.npz')[f'LAS__{aid}']
    it['valid'] = valid
    it['maps'] = maps
    s1p = OUT / 's1' / f'{aid}.npz'
    it['s1'] = dict(np.load(s1p)) if s1p.exists() else None
    return it


# ---------- 1. OSM support spacing ----------

def osm_supports(it):
    """Supports (towers/poles) and spans between directly consecutive supports on OSM power ways."""
    p = Path(it['dir']) / 'osm' / 'overpass_power.json'
    d = load(p)
    nodes = {e['id']: e for e in d['elements'] if e['type'] == 'node'}
    aoi = box(*it['bounds'])
    sup, spans = {}, []
    for w in (e for e in d['elements'] if e['type'] == 'way'):
        tags = w.get('tags', {})
        if tags.get('power') not in ('line', 'minor_line'):
            continue
        kv = voltage_kv(tags)
        vcls = 'hv' if (kv is not None and kv >= 110) else 'mv'
        refs = w.get('nodes', [])
        for r0, r1 in zip(refs[:-1], refs[1:]):
            n0, n1 = nodes.get(r0), nodes.get(r1)
            if n0 is None or n1 is None:
                continue
            if n0.get('tags', {}).get('power') not in ('tower', 'pole') or n1.get('tags', {}).get('power') not in ('tower', 'pole'):
                continue
            x0, x1 = np.array(TO_M(n0['lon'], n0['lat'])), np.array(TO_M(n1['lon'], n1['lat']))
            mid = 0.5 * (x0 + x1)
            if not aoi.contains(Point(*mid)):
                continue
            spans.append({'way': w['id'], 'kv': kv, 'vcls': vcls, 'm': float(np.linalg.norm(x1 - x0)),
                          'a': x0.tolist(), 'b': x1.tolist(), 'mid': mid.tolist(), 'nodes': [r0, r1]})
        for r in refs:
            n = nodes.get(r)
            if n is not None and n.get('tags', {}).get('power') in ('tower', 'pole'):
                xy = TO_M(n['lon'], n['lat'])
                if aoi.contains(Point(*xy)):
                    sup.setdefault(r, {'id': r, 'xy': list(xy), 'vcls': vcls, 'kind': n['tags']['power'], 'kv': kv})
    return list(sup.values()), spans


def spacing_summary(spans):
    out = {}
    for name, sel in (('all', lambda s: True), ('hv', lambda s: s['vcls'] == 'hv'), ('mv', lambda s: s['vcls'] == 'mv')):
        m = np.array([s['m'] for s in spans if sel(s)])
        m = m[(m > 5) & (m < 1000)]                       # drop duplicate nodes and gross tagging gaps
        out[name] = {'n_spans': int(len(m)), 'mean_m': float(m.mean()) if len(m) else None,
                     'median_m': float(np.median(m)) if len(m) else None,
                     'q10_q90_m': [float(np.quantile(m, 0.1)), float(np.quantile(m, 0.9))] if len(m) else None}
    return out


# ---------- 2. objects and chains ----------

def chain_lengths(segs, snap=15.0, max_angle_deg=25.0):
    """Group segments into chains through shared ends by good continuation; return chain length per segment.

    At each node (ends within ``snap`` m), ends are paired greedily by the smallest deflection
    (outward directions anti-parallel within ``max_angle_deg``). Paired segments join a chain
    (union-find); unpaired ends terminate it.
    """
    n = len(segs)
    if n == 0:
        return np.zeros(0)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    ends = []
    for i, s in enumerate(segs):
        g = s['geom']
        c = shapely.get_coordinates(g)
        for at_start, xy in ((True, c[0]), (False, c[-1])):
            ends.append((i, xy, _end_dir(g, at_start)))
    from scipy.spatial import cKDTree
    tree = cKDTree(np.array([e[1] for e in ends]))
    cos_max = np.cos(np.radians(max_angle_deg))
    cand = []
    for a, b in tree.query_pairs(snap):
        ia, _, da = ends[a]
        ib, _, db = ends[b]
        if ia == ib:
            continue
        dev = float(da @ (-db))
        if dev >= cos_max:
            cand.append((-dev, a, b))
    used = set()
    for _, a, b in sorted(cand):
        if a in used or b in used:
            continue
        used.update((a, b))
        ra, rb = find(ends[a][0]), find(ends[b][0])
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    L = np.array([s['geom'].length for s in segs])
    tot = {r: L[roots == r].sum() for r in np.unique(roots)}
    return np.array([tot[r] for r in roots]), roots


def extract_objects(it, key):
    p = it['maps'][key]
    segs = extract_nms(p, it['valid'], it['transform'], eps_log10=0.0)
    if segs:
        cl, roots = chain_lengths(segs)
        for s, c, r in zip(segs, cl, roots):
            s['chain_m'] = float(c)
            s['chain_id'] = int(r)
    return segs


def seg_truth(seg, it):
    """Majority reference class of a segment (>= 40% of its 10 m samples), split by voltage."""
    ln = seg['geom']
    s = np.arange(RES / 2, ln.length, RES) if ln.length > RES else np.array([ln.length / 2])
    lab, inside = sample_class(it, shapely.get_coordinates(shapely.line_interpolate_point(ln, s)))
    lab = lab[inside]
    if not len(lab):
        return 'none'
    grp = np.array(['power_hv' if v == 1 else 'power_mv' if v == 2 else 'road' if v in (3, 4)
                    else 'other_las' if v in CLASSES else 'ignored_line' if v == 20 else 'none' for v in lab])
    vals, cnt = np.unique(grp, return_counts=True)
    for j in np.argsort(-cnt):
        if vals[j] != 'none' and cnt[j] / len(grp) >= 0.4:
            return str(vals[j])
    return 'none'


# ---------- 4. metrics ----------

def road_power_counts(items, segs_per):
    """Extra correctness counts: share of detected 10 m samples within a road-class buffer."""
    n = r = 0
    for it, segs in zip(items, segs_per):
        xy = [shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
              for s in segs if s['geom'].length >= RES]
        if not xy:
            continue
        lab, inside = sample_class(it, np.vstack(xy))
        n += int(inside.sum())
        r += int(np.sum(inside & np.isin(lab, (3, 4))))
    return r / max(n, 1)


def evaluate(items, segs_per, refs, boot='aoi'):
    res = line_eval(items, segs_per, refs)
    res['correctness_road'] = road_power_counts(items, segs_per)
    cb = res['completeness_by_class']
    rl = res['reference_km_by_class']
    rk = rl['road_major'] + rl['road_minor']
    res['completeness_road'] = ((cb['road_major'] or 0) * rl['road_major'] + (cb['road_minor'] or 0) * rl['road_minor']) / rk if rk else None
    if boot == 'aoi' and len(items) > 3:
        res['ci95'] = aoi_bootstrap(res['per_aoi'])
    elif boot == 'tile':
        res['ci95'] = aoi_bootstrap(line_eval_tiles(items, segs_per, refs))
    keep = ('completeness_all_pos', 'correctness_pos', 'f_all_pos', 'completeness_power', 'completeness_power_hv',
            'correctness_power', 'f_power', 'completeness_road', 'correctness_road', 'detected_km',
            'completeness_by_class', 'reference_km_by_class', 'ci95')
    return {k: res[k] for k in keep if k in res}


def apply_filter(segs, L_min):
    return [s for s in segs if s.get('chain_m', s['geom'].length) >= L_min]


# ---------- 5. Sentinel-1 along objects ----------

def _s1_sample(arr, t5, xy):
    cols = np.floor((xy[:, 0] - t5[2]) / t5[0]).astype(int)
    rows = np.floor((xy[:, 1] - t5[5]) / t5[4]).astype(int)
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    out = np.full(len(xy), np.nan, 'float32')
    out[ok] = arr[rows[ok], cols[ok]]
    return out


def db(x):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10 * np.log10(x)


def profile_points(ln):
    """Positions and unit normals at 5 m intervals, including across any linked gaps."""
    L = ln.length
    s = np.arange(S1_STEP / 2, L, S1_STEP)
    pts = shapely.get_coordinates(shapely.line_interpolate_point(ln, s))
    pa = shapely.get_coordinates(shapely.line_interpolate_point(ln, np.clip(s - 5, 0, L)))
    pb = shapely.get_coordinates(shapely.line_interpolate_point(ln, np.clip(s + 5, 0, L)))
    d = pb - pa
    nr = np.linalg.norm(d, axis=1, keepdims=True)
    nr[nr == 0] = 1
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / nr
    return pts, nrm


def profile_excess(A, t5, pts, nrm):
    """Cross-track maximum within 10 m, in dB over a 200 m running median."""
    cross = np.stack([_s1_sample(A, t5, pts + nrm * o) for o in (-10, -5, 0, 5, 10)])
    prof = np.fmax.reduce(cross, axis=0)
    if np.isfinite(prof).sum() < 10:
        return None
    P = db(prof)
    valid = np.isfinite(P)
    P = np.where(valid, P, np.nanmedian(P))
    return cross[2], P - ndimage.median_filter(P, size=41, mode='nearest'), valid


def s1_object_features(ln, width, s1, spacing):
    """RTC mean profiles, local maxima (+-50 m) at least 3 dB above background and comb tests."""
    t5 = s1['transform']
    L = ln.length
    if L < 60:
        return None
    pts, nrm = profile_points(ln)
    feats = {}
    excess = {}
    off_f = min(max(width, 10.0) / 2 + 20.0, 80.0)
    for pol in ('vv', 'vh'):
        A = s1[f'{pol}_mean']
        profile = profile_excess(A, t5, pts, nrm)
        if profile is None:
            return None
        centre, E, _ = profile
        flank = np.concatenate([_s1_sample(A, t5, pts + nrm * off_f), _s1_sample(A, t5, pts - nrm * off_f)])
        locmax = E >= ndimage.maximum_filter(E, size=21, mode='nearest')
        peaks = np.flatnonzero(locmax & (E >= 3.0))
        km = L / 1000
        feats[f'{pol}_centre_db'] = float(db(np.nanmedian(centre)))
        feats[f'{pol}_flank_db'] = float(db(np.nanmedian(flank)))
        feats[f'{pol}_contrast_db'] = feats[f'{pol}_centre_db'] - feats[f'{pol}_flank_db']
        feats[f'{pol}_peaks_per_km'] = len(peaks) / km
        feats[f'{pol}_p95_excess_db'] = float(np.quantile(E, 0.95))
        feats[f'{pol}_max_excess_db'] = float(E.max())
        excess[pol] = E
        if len(peaks) >= 3:
            gaps = np.diff(peaks) * S1_STEP
            feats[f'{pol}_peak_gap_cv'] = float(gaps.std() / gaps.mean())
            for k in ('hv', 'mv'):
                sp = spacing[k]['mean_m']
                feats[f'{pol}_gap_match_{k}'] = float(np.mean(np.abs(gaps / sp - np.round(gaps / sp)) < 0.2) *
                                                     (np.round(gaps / sp) >= 1).mean())
        else:
            feats[f'{pol}_peak_gap_cv'] = np.nan
            feats[f'{pol}_gap_match_hv'] = np.nan
            feats[f'{pol}_gap_match_mv'] = np.nan
    seed = int(abs(hash((round(L, 1), round(float(pts[0, 0]), 1), round(float(pts[0, 1]), 1)))) % (2 ** 31))
    for name, E in (('vv', excess['vv']), ('vh', excess['vh']), ('both', 0.5 * (excess['vv'] + excess['vh']))):
        z, pval, per, n_teeth = comb_test(E, np.random.default_rng(seed))
        feats[f'comb_z_{name}'] = z
        feats[f'comb_p_{name}'] = pval
        if name == 'both':
            feats['comb_period_m'] = per
            feats['comb_teeth'] = n_teeth
    return feats


COMB_PERIODS_M = np.arange(150, 451, 10)     # band around the >= 110 kV span distribution (dev q10-q90: 189-408 m)
COMB_PERMS = 199
COMB_NULL = "irregular combs, gaps U[0.5P, 1.5P]"

def _comb_value(W, t, P):
    """Best mean of W over teeth phase + t (all phases 0..P-1); t are tooth offsets from the first tooth."""
    idx = np.arange(P)[:, None] + t[None, :]
    return W[idx].mean(1).max()


def comb_test(E, rng, periods_m=COMB_PERIODS_M):
    """Periodic bright-point (tower comb) scan on an along-line excess profile E (dB, 5 m samples).

    W is E maximised over +-10 m so a tooth tolerates small positional errors. The statistic is the
    best comb mean over periods in periods_m and all phases (teeth k * P). Null: the same
    statistic for irregular combs of the same density on the same profile (gaps uniform in
    [0.5 P, 1.5 P], all phases), so the test asks whether regular spacing beats irregular spacing.
    Returns (z, one-sided p, best period m, teeth at best period).
    """
    periods = [int(round(p / S1_STEP)) for p in periods_m]
    N = len(E)
    if N < 3 * periods[0]:
        return np.nan, np.nan, np.nan, 0
    W = ndimage.maximum_filter1d(E, size=5, mode='nearest')
    t_obs, best_p, best_k = -np.inf, np.nan, 0
    null = np.full(COMB_PERMS, -np.inf)
    for P in periods:
        K = (N - P) // P + 1
        if K < 3:
            continue
        v = _comb_value(W, np.arange(K) * P, P)
        if v > t_obs:
            t_obs, best_p, best_k = v, P * S1_STEP, K
        for r in range(COMB_PERMS):
            t = np.concatenate([[0], np.cumsum(rng.integers(int(0.5 * P), int(1.5 * P) + 1, K - 1))])
            t = t[t <= N - P]
            if len(t) >= 3:
                null[r] = max(null[r], _comb_value(W, t, P))
    sd = null.std()
    z = float((t_obs - null.mean()) / sd) if sd > 0 else np.nan
    pval = float((1 + np.sum(null >= t_obs)) / (1 + COMB_PERMS))
    return z, pval, float(best_p), int(best_k)


def disc_max(A, t5, xy, r=10.0):
    offs = [(dx, dy) for dx in np.arange(-r, r + 1, 5) for dy in np.arange(-r, r + 1, 5) if dx * dx + dy * dy <= r * r]
    return np.nanmax(np.stack([_s1_sample(A, t5, xy + np.array(o)) for o in offs]), 0)


def tower_check(it, sups, spans):
    """VV/VH temporal mean (max within 10 m) at OSM supports, mid-span points and mapped-road points."""
    s1 = it['s1']
    if s1 is None or not sups:
        return None
    t5 = s1['transform']
    sup_xy = np.array([s['xy'] for s in sups])
    out = {'aoi': it['aid'], 'split': it['split']}
    pw_lines = [shape(f['geometry']) for f in it['ref'] if f['properties']['cls'] in (1, 2)]
    pw_all = shapely.union_all(pw_lines) if pw_lines else None
    roads = [shape(f['geometry']).intersection(box(*it['bounds']).buffer(-20)) for f in it['ref']
             if f['properties']['cls'] in (3, 4)]
    road_pts = []
    for g in roads:
        for ln in ([g] if isinstance(g, LineString) else [x for x in getattr(g, 'geoms', []) if isinstance(x, LineString)]):
            if ln.length > 50:
                road_pts.append(shapely.get_coordinates(shapely.line_interpolate_point(ln, np.arange(25, ln.length, 100))))
    road_xy = np.vstack(road_pts) if road_pts else np.zeros((0, 2))
    if pw_all is not None and len(road_xy):
        far = shapely.distance(shapely.points(road_xy), pw_all) > 60
        road_xy = road_xy[far]
    for pol in ('vv', 'vh'):
        A = s1[f'{pol}_mean']
        out[f'{pol}_support'] = db(disc_max(A, t5, sup_xy)).tolist()
        out[f'{pol}_road'] = db(disc_max(A, t5, road_xy)).tolist() if len(road_xy) else []
        if spans:
            mid = np.array([s['mid'] for s in spans])
            # Paired: each span's mid-point against the mean of its two end supports.
            a = db(disc_max(A, t5, np.array([s['a'] for s in spans])))
            b = db(disc_max(A, t5, np.array([s['b'] for s in spans])))
            m = db(disc_max(A, t5, mid))
            out[f'{pol}_span_ends'] = (0.5 * (a + b)).tolist()
            out[f'{pol}_span_mid'] = m.tolist()
    out['support_vcls'] = [s['vcls'] for s in sups]
    out['span_vcls'] = [s['vcls'] for s in spans]
    out['span_m'] = [s['m'] for s in spans]
    out['span_way'] = [s['way'] for s in spans]
    return out


# ---------- driver ----------

def process_aoi(a, spacing_rules, spacing):
    it = load_item(a)
    refs = ref_samples(it)
    sups, spans = osm_supports(it)
    objs = {}
    for key in [k for k in ('MOSS_max', 'MOSS_mean', 'V5_LAS') if k in it['maps']]:
        segs = extract_objects(it, key)
        for s in segs:
            s['truth'] = seg_truth(s, it)
            if it['s1'] is not None and spacing is not None:
                s['s1'] = s1_object_features(s['geom'], s.get('width_m') or 10.0, it['s1'], spacing)
            pm = it['maps'].get('MOSS_max')
            if pm is not None:
                xy = shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
                from subgrid.linear_v4 import sample_raster
                v = sample_raster(pm, xy, it['transform'])
                s['moss_med'] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
            c = shapely.get_coordinates(s['geom'])
            s['straight'] = float(np.linalg.norm(c[-1] - c[0]) / max(s['geom'].length, 1))
        objs[key] = segs
    tc = tower_check(it, sups, spans) if spacing is not None else None
    slim = {k: v for k, v in it.items() if k not in ('maps', 's1')}
    return slim, refs, objs, sups, spans, tc


def run(args):
    t0 = time.time()
    reg = load(OUT / 'aois.json')['aois']
    reg = [a for a in reg if (MOSS / a['aoi_id'] / 'moss_p10_max.tif').exists() or args.allow_missing]
    # 1. spacing on development AOIs only
    dev_spans = []
    for a in reg:
        if a['split'] == 'dev':
            it = {'dir': a['dir'], 'bounds': tuple(a['bounds'])}
            dev_spans += osm_supports(it)[1]
    spacing = spacing_summary(dev_spans)
    rules = {'none': 0.0}
    for k in ('mv', 'all', 'hv'):
        rules[f'N{N_SUPPORTS}_{k}'] = (N_SUPPORTS - 1) * spacing[k]['mean_m']
    print('spacing', {k: (v['n_spans'], round(v['mean_m'] or 0)) for k, v in spacing.items()}, 'rules', rules, flush=True)

    results = Parallel(n_jobs=args.jobs, verbose=0)(delayed(process_aoi)(a, rules, spacing) for a in reg)
    items = [r[0] for r in results]
    refs = [r[1] for r in results]
    objs = [r[2] for r in results]
    all_spans = [s | {'aoi': it['aid'], 'split': it['split']} for it, r in zip(items, results) for s in r[4]]
    towers = [r[5] for r in results if r[5] is not None]
    print('objects extracted', f'{time.time() - t0:.0f}s', flush=True)

    out = {'created_utc': now(), 'python_source_commit': commit(), 'n_aois': {s: sum(i['split'] == s for i in items) for s in SPLITS},
           'spacing_dev_osm': spacing, 'spacing_by_split': {}, 'rules_m': rules, 'metrics': {}, 'sweep': {}}
    for sp in SPLITS:
        out['spacing_by_split'][sp] = spacing_summary([s for s in all_spans if s['split'] == sp])

    # 4. metrics
    for key in ('MOSS_max', 'MOSS_mean', 'V5_LAS'):
        for sp in SPLITS:
            idx = [i for i, it in enumerate(items) if it['split'] == sp and key in objs[i]]
            if not idx:
                continue
            its, rf = [items[i] for i in idx], [refs[i] for i in idx]
            boot = 'tile' if sp == 'test_v5' else 'aoi'
            for rname, L in rules.items():
                segs = [apply_filter(objs[i][key], L) for i in idx]
                out['metrics'][f'{key}|{sp}|{rname}'] = evaluate(its, segs, rf, boot=boot) | {'L_min_m': L}
            sw = []
            for L in SWEEP:
                segs = [apply_filter(objs[i][key], L) for i in idx]
                r = evaluate(its, segs, rf, boot=None)
                sw.append({'L_min_m': L} | {k: r[k] for k in ('completeness_all_pos', 'correctness_pos', 'f_all_pos',
                                                              'completeness_power', 'correctness_power', 'f_power',
                                                              'completeness_road', 'correctness_road', 'detected_km')})
            out['sweep'][f'{key}|{sp}'] = sw
            m = out['metrics'][f'{key}|{sp}|none']
            print(key, sp, 'LAS C/K', round(m['completeness_all_pos'], 3), round(m['correctness_pos'], 3),
                  'power C/K', round(m['completeness_power'], 3), round(m['correctness_power'], 3), flush=True)

    # object tables
    rows = []
    for it, ob in zip(items, objs):
        for key, segs in ob.items():
            for s in segs:
                rows.append({'aoi': it['aid'], 'split': it['split'], 'map': key, 'truth': s['truth'],
                             'length_m': s['geom'].length, 'chain_m': s.get('chain_m', s['geom'].length),
                             'width_m': s.get('width_m'), 'nfa': s.get('nfa_log10'), 'straight': s['straight'],
                             'moss_med': s.get('moss_med'), **(s.get('s1') or {})})
    save(OUT / 'objects.json', {'rows': [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                                         for r in rows]})
    out['s1'] = s1_analysis(rows, rules)
    out['towers'] = tower_summary(towers)
    out['classifier'] = classify(rows, rules)
    save(OUT / 'results.json', jsonable(out))
    save(OUT / 'towers.json', jsonable({'towers': towers}))
    save(OUT / 'spans.json', jsonable({'spans': [{k: v for k, v in s.items() if k in ('aoi', 'split', 'vcls', 'kv', 'm')}
                                                 for s in all_spans]}))
    write_geojson(items, objs, rules)
    print('done', f'{time.time() - t0:.0f}s', flush=True)


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


S1_FEATS = ('vv_centre_db', 'vv_contrast_db', 'vv_peaks_per_km', 'vv_p95_excess_db', 'vv_max_excess_db',
            'vv_gap_match_hv', 'vh_centre_db', 'vh_contrast_db', 'vh_peaks_per_km', 'vh_p95_excess_db',
            'vh_max_excess_db', 'comb_z_vv', 'comb_z_vh', 'comb_z_both')
CLS_ORDER = ('power_hv', 'power_mv', 'road', 'other_las', 'ignored_line', 'none')


def _auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return None
    u = stats.mannwhitneyu(pos, neg).statistic
    return float(u / (len(pos) * len(neg)))


def s1_analysis(rows, rules):
    """Per-class medians and power-vs-road / power-vs-rest separability of S1 features."""
    out = {}
    for key in ('MOSS_max', 'V5_LAS'):
        for rname in ('none', f'N{N_SUPPORTS}_all'):
            R = [r for r in rows if r['map'] == key and r['chain_m'] >= rules[rname] and 'vv_centre_db' in r]
            if not R:
                continue
            res = {'n_by_class': {c: sum(r['truth'] == c for r in R) for c in CLS_ORDER}, 'features': {}}
            for f in S1_FEATS + ('moss_med', 'length_m', 'chain_m', 'straight'):
                val = {c: [r[f] for r in R if r['truth'] == c and r.get(f) is not None] for c in CLS_ORDER}
                pw = val['power_hv'] + val['power_mv']
                rest = [r[f] for r in R if not r['truth'].startswith('power') and r.get(f) is not None]
                ks_r = stats.ks_2samp(pw, val['road']) if len(pw) >= 5 and len(val['road']) >= 5 else None
                res['features'][f] = {
                    'median_by_class': {c: (float(np.nanmedian(v)) if len(v) else None) for c, v in val.items()},
                    'auc_power_vs_road': _auc(pw, val['road']), 'auc_power_vs_rest': _auc(pw, rest),
                    'auc_hv_vs_road': _auc(val['power_hv'], val['road']),
                    'auc_mv_vs_road': _auc(val['power_mv'], val['road']),
                    'ks_power_vs_road': ([float(ks_r.statistic), float(ks_r.pvalue)] if ks_r is not None else None)}
            comb = {}
            span_hv = 288.7
            for c in CLS_ORDER + ('power',):
                for lo, hi, tag in ((0, 5, 'lt5'), (5, 10, '5to9'), (10, 1e9, 'ge10')):
                    S = [r for r in R if (r['truth'].startswith('power') if c == 'power' else r['truth'] == c)
                         and lo <= r['length_m'] / span_hv < hi and r.get('comb_p_both') is not None]
                    if S:
                        comb[f'{c}|{tag}'] = {'n': len(S), **{f'share_p_lt_0_05_{pol}': float(np.mean([r[f'comb_p_{pol}'] < 0.05 for r in S]))
                                                           for pol in ('vv', 'vh', 'both')},
                                              'median_z_both': float(np.nanmedian([r['comb_z_both'] for r in S]))}
            res['comb'] = comb
            out[f'{key}|{rname}'] = res
    return out


def line_cumulative(towers):
    """Per mapped line (OSM way within one AOI): pooled support-minus-mid-span excess over its spans.

    Answers whether lines with many supports show a significant cumulative excess even when single
    supports are not distinguishable. Spans sharing a support are not independent; p-values are
    one-sided Wilcoxon signed-rank tests and are optimistic for that reason.
    """
    out = {}
    for pol in ('vv', 'vh', 'both'):
        for vc in ('hv', 'mv'):
            lines = []
            for t in towers:
                if not t['span_way']:
                    continue
                if pol == 'both':
                    e = 0.5 * (np.array(t['vv_span_ends'], float) + np.array(t['vh_span_ends'], float))
                    m = 0.5 * (np.array(t['vv_span_mid'], float) + np.array(t['vh_span_mid'], float))
                else:
                    e, m = np.array(t[f'{pol}_span_ends'], float), np.array(t[f'{pol}_span_mid'], float)
                way, vcls = np.array(t['span_way']), np.array(t['span_vcls'])
                for w in np.unique(way[vcls == vc]):
                    sel = (way == w) & np.isfinite(e) & np.isfinite(m)
                    d = e[sel] - m[sel]
                    if len(d) >= 2:
                        p = float(stats.wilcoxon(d, alternative='greater').pvalue) if len(d) >= 5 else None
                        lines.append({'aoi': t['aoi'], 'way': int(w), 'n_spans': int(len(d)), 'mean_db': float(d.mean()), 'p': p})
            res = {}
            for kmin in (5, 10):
                L = [x for x in lines if x['n_spans'] >= kmin]
                res[f'lines_ge_{kmin}_spans'] = {
                    'n_lines': len(L), 'share_mean_positive': float(np.mean([x['mean_db'] > 0 for x in L])) if L else None,
                    'share_p_lt_0_05': float(np.mean([x['p'] < 0.05 for x in L])) if L else None,
                    'median_mean_db': float(np.median([x['mean_db'] for x in L])) if L else None}
            res['lines'] = lines
            out[f'{pol}_{vc}'] = res
    return out


def tower_summary(towers):
    out = {'per_line': line_cumulative(towers)}
    for pol in ('vv', 'vh'):
        for vc in ('hv', 'mv'):
            sup = np.concatenate([np.array(t[f'{pol}_support'])[np.array(t['support_vcls']) == vc] for t in towers
                                  if len(t['support_vcls'])]) if towers else np.array([])
            ends = np.concatenate([np.array(t.get(f'{pol}_span_ends', []))[np.array(t['span_vcls']) == vc] for t in towers
                                   if len(t['span_vcls'])]) if towers else np.array([])
            mids = np.concatenate([np.array(t.get(f'{pol}_span_mid', []))[np.array(t['span_vcls']) == vc] for t in towers
                                   if len(t['span_vcls'])]) if towers else np.array([])
            ok = np.isfinite(ends) & np.isfinite(mids)
            diff = ends[ok] - mids[ok]
            n_aoi = sum(1 for t in towers if np.sum(np.array(t['span_vcls']) == vc) > 0)
            out[f'{pol}_{vc}'] = {
                'n_supports': int(np.isfinite(sup).sum()), 'n_spans': int(ok.sum()), 'n_aois_with_spans': n_aoi,
                'support_median_db': float(np.nanmedian(sup)) if np.isfinite(sup).any() else None,
                'paired_end_minus_mid_db_median': float(np.median(diff)) if len(diff) else None,
                'paired_share_end_brighter': float(np.mean(diff > 0)) if len(diff) else None,
                'wilcoxon_p': float(stats.wilcoxon(diff).pvalue) if len(diff) >= 10 else None,
                'auc_end_vs_mid': _auc(ends[ok], mids[ok])}
        road = np.concatenate([np.array(t[f'{pol}_road']) for t in towers]) if towers else np.array([])
        out[f'{pol}_road_points'] = {'n': int(np.isfinite(road).sum()),
                                     'median_db': float(np.nanmedian(road)) if np.isfinite(road).any() else None}
        for vc in ('hv', 'mv'):
            sup = np.concatenate([np.array(t[f'{pol}_support'])[np.array(t['support_vcls']) == vc] for t in towers
                                  if len(t['support_vcls'])]) if towers else np.array([])
            out[f'{pol}_{vc}']['auc_support_vs_road_points'] = _auc(sup, road)
    return out


def classify(rows, rules):
    """Power vs other objects: train on development objects, score on south-east and v5-test objects."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    groups = {'geometry': ('length_m', 'chain_m', 'width_m', 'nfa', 'straight'),
              'geometry+moss': ('length_m', 'chain_m', 'width_m', 'nfa', 'straight', 'moss_med'),
              's1': S1_FEATS, 'geometry+s1': ('length_m', 'chain_m', 'width_m', 'nfa', 'straight') + S1_FEATS,
              'geometry+moss+s1': ('length_m', 'chain_m', 'width_m', 'nfa', 'straight', 'moss_med') + S1_FEATS}
    out = {}
    for key in ('MOSS_max', 'V5_LAS'):
        for rname in ('none', f'N{N_SUPPORTS}_all'):
            R = [r for r in rows if r['map'] == key and r['chain_m'] >= rules[rname] and 'vv_centre_db' in r]
            tr = [r for r in R if r['split'] == 'dev']
            te = [r for r in R if r['split'] != 'dev']
            if len(te) < 20 or sum(r['truth'].startswith('power') for r in te) < 5:
                continue
            res = {'n_train': len(tr), 'n_test': len(te), 'test_power_share': float(np.mean([r['truth'].startswith('power') for r in te]))}
            for g, cols in groups.items():
                X = lambda S: np.array([[np.nan if r.get(c) is None else r[c] for c in cols] for r in S], float)
                y = lambda S: np.array([r['truth'].startswith('power') for r in S], int)
                w = lambda S: np.array([r['length_m'] for r in S])
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                     min_samples_leaf=20, random_state=0)
                clf.fit(X(tr), y(tr))
                pr = clf.predict_proba(X(te))[:, 1]
                res[g] = {'auc': float(roc_auc_score(y(te), pr)), 'ap': float(average_precision_score(y(te), pr)),
                          'ap_length_weighted': float(average_precision_score(y(te), pr, sample_weight=w(te)))}
            out[f'{key}|{rname}'] = res
    return out


def write_geojson(items, objs, rules):
    from shapely.geometry import mapping
    gdir = OUT / 'objects'
    gdir.mkdir(parents=True, exist_ok=True)
    for it, ob in zip(items, objs):
        feats = []
        for key, segs in ob.items():
            for s in segs:
                feats.append({'type': 'Feature', 'geometry': mapping(s['geom']),
                              'properties': {'map': key, 'truth': s['truth'], 'length_m': round(s['geom'].length, 1),
                                             'chain_m': round(s.get('chain_m', 0), 1),
                                             'kept_N5_all': bool(s.get('chain_m', 0) >= rules[f'N{N_SUPPORTS}_all']),
                                             'nfa_log10': None if s.get('nfa_log10') is None else max(float(s['nfa_log10']), -1000.0)}})
        save(gdir / f'{it["aid"]}_objects_epsg3301.geojson', {'type': 'FeatureCollection', 'features': feats})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--allow-missing', action='store_true', help='include AOIs without MOSS output (v5 map only)')
    a = ap.parse_args()
    run(a)


if __name__ == '__main__':
    main()
