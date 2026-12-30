"""Add spent test areas with shared corridors to the fold-0 fit. See tasks/Shared-Corridor-Training.md (revision 1).

Commands (run from the repository root, each into a new directory)
  pool --out DIR                      Stage 0. Recompute the WP0 components, the pool, its exclusions and counts, and
                                      the arms S and U (D1, D2). Check feature names, missing columns, yP against the
                                      v3 target recomputed from OSM, and 1 km footprints. Per-feature medians,
                                      descriptive. Fits nothing.
  reproduce --pool DIR --out DIR      Stage 0. With no added areas the new fit path must give the seed-0 fold-0 and
                                      inner maps bit-identically. Development rows of every planned fit equal
                                      jepa_compare.sample_points. Disc peaks and scoring on A0 seeds 0-4 equal the
                                      never-found raw values and the Stage 2 flags. No fit with an added area runs.
  freeze --pool DIR --reproduce DIR --out DIR
  run --freeze DIR --out DIR          Stage 1, once: 40 fits, every map hashed, raw peaks and scores saved before any
                                      difference or reading.

The P_v4 recipe is unchanged: 218 cached features, the broad v3 target yP, all positives, linear_v4.hgb(seed), and the
same seed for sample and model. Added areas follow the development areas in the sampling order, so the development
rows of every fit equal A0's for that seed. Development areas keep 12,000 negatives each; an arm's added areas share
48,000 negatives (D2). No outer map is opened, and no added area is predicted or scored.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import box

from subgrid import chain_significance as cs
from subgrid import corridor_ml_v3 as v3
from subgrid import jepa_compare as jc
from subgrid import jepa_wp0 as w0
from subgrid import linear_v4 as v4
from subgrid import never_found as nf
from subgrid import pv4_refit
from subgrid import ridge_response as rr
from subgrid.corridor_data import commit, load, now, save, sha

ROOT = jc.ROOT
PROTOCOL = 'tasks/Shared-Corridor-Training.md'
APPROVED_PROTOCOL_SHA256 = '5250051beadc380547a8ed2fe98eab78609c473edf517e36f081c1424749a96f'
NF = 'runs/never-found-20261230'
PINNED = {
    f'{NF}/freeze/freeze.json': '9a52c1b404f65f62840f2db768eb79ba4c7b99e5cd059488a3f4018932976a68',
    f'{NF}/measure/raw.json': '9b296e86209ff4b9888264cf6d116b7a08f108c2eb97c7f5fb7650b3370433ce',
    f'{NF}/prepare/settings.csv': 'e04e84484b225031233ad788f07363e448b3759aad78369e1e4e7553e9bda019',
}
CACHE_DIRS = {'fresh_hv': 'runs/power-hv-20261221/fresh/cache', 'fresh_v7': 'runs/power-hv-20261222/fresh/cache',
              'test_v5': 'runs/linear-v5/test_cache'}
# area: (eligible >= 110 kV spans, shared spans, ways with spans, positive yP cells), counted while drafting
EXPECT = {
    'fresh_hv_01': (48, 0, 1, 4045), 'fresh_hv_02': (23, 0, 1, 3236), 'fresh_hv_03': (66, 0, 2, 8868),
    'fresh_hv_06': (40, 1, 2, 3466), 'fresh_hv_07': (44, 0, 3, 3251), 'fresh_hv_08': (42, 0, 1, 3033),
    'fresh_hv_09': (30, 0, 1, 4150), 'fresh_v7_01': (138, 67, 10, 14364), 'fresh_v7_03': (43, 0, 1, 3496),
    'fresh_v7_04': (43, 18, 1, 3172), 'fresh_v7_05': (35, 0, 1, 3155), 'fresh_v7_06': (47, 1, 3, 3352),
    'test_v5_01': (25, 0, 1, 3302), 'test_v5_02': (42, 19, 1, 6691), 'test_v5_04': (42, 12, 2, 4052),
}
NO_CACHE = ('test_se_02', 'test_se_03', 'test_se_05', 'test_se_06', 'test_se_09')
ARMS_EXPECTED = {'S': ['fresh_v7_01', 'fresh_v7_04', 'test_v5_02', 'test_v5_04'],
                 'U': ['fresh_hv_02', 'fresh_hv_03', 'fresh_hv_07', 'fresh_hv_08', 'fresh_v7_03', 'fresh_v7_05',
                       'test_v5_01']}
G1 = ['dev_01', 'dev_04', 'dev_05', 'dev_19']
SHARED_MIN = 10
DEV_NEG = 12000
ADDED_NEG = 48000
HALO_M = 1000.0
SEEDS = (0, 1, 2, 3, 4)
READING = {'setting': 0.10, 'positive_seeds': 4, 'omit': 0.05, 'setting_vs_A0': 0.10, 'amount': 0.10,
           'amount_vs_setting': 0.05, 'weak': 0.05, 'specific': 0.05}
ADOPT = {'g1_vs_A0': 10, 'g1_vs_U': 5, 'off_power_ratio': 1.25}
TOL = 1e-12
MARKER = 'RUN_MARKER'
CODE = ('subgrid/shared_training.py', 'tests/test_shared_training.py')


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- pure pieces (tested on synthetic data) ----------

def negatives(n_areas, total=ADDED_NEG):
    """Equal shares of an arm's added negatives; any remainder goes one each to the first areas in sorted order."""
    base, extra = divmod(total, n_areas)
    return [base + 1 if i < extra else base for i in range(n_areas)]


def draw(y, max_neg, rng):
    """The rows jepa_compare.sample_points draws for one area: all positives, up to max_neg negatives."""
    pos, neg = np.argwhere(y == 1), np.argwhere(y == 0)
    if len(neg) > max_neg:
        neg = neg[rng.choice(len(neg), max_neg, replace=False)]
    return np.vstack([pos, neg])


def matrix(sources, seed):
    """sources: [(load, max_neg)] in sampling order; load() returns (rows(pts) -> features, y). One generator for
    all areas, as in jepa_compare.sample_points. Returns X, y and the drawn cells per source."""
    rng = np.random.default_rng(seed)
    Xs, ys, cells = [], [], []
    for get, max_neg in sources:
        rows, y = get()
        pts = draw(y, max_neg, rng)
        Xs.append(rows(pts))
        ys.append(y[pts[:, 0], pts[:, 1]])
        cells.append(pts)
    return np.vstack(Xs), np.concatenate(ys), cells


def closest_subset(positives, target):
    """D2: the subset whose positive total is closest to target; ties to fewer areas, then the first sorted list."""
    ids = sorted(positives)
    best = None
    for r in range(1, len(ids) + 1):
        for c in combinations(ids, r):
            key = (abs(sum(positives[a] for a in c) - target), r, c)
            best = key if best is None or key < best else best
    return list(best[2])


def select_arms(counts):
    """D1 and D2. counts: {area: (spans, shared, ways, positives)}. Returns (S, U, neither)."""
    s = sorted(a for a, c in counts.items() if c[1] >= SHARED_MIN)
    single = {a: c[3] for a, c in counts.items() if c[1] == 0}
    u = closest_subset(single, sum(counts[a][3] for a in s)) if s and single else []
    neither = sorted(a for a in counts if a not in s and a not in u)
    return s, u, neither


def arm_areas(arm):
    """Added areas and their negatives for an arm: S, U or S-<area> (S without that area, 12,000 each)."""
    if arm == 'A0':
        return [], []
    if arm in ('S', 'U'):
        areas = ARMS_EXPECTED[arm]
        return areas, negatives(len(areas))
    require(arm.startswith('S-') and arm[2:] in ARMS_EXPECTED['S'], f'Unknown arm {arm}')
    areas = [a for a in ARMS_EXPECTED['S'] if a != arm[2:]]
    return areas, [ADDED_NEG // len(ARMS_EXPECTED['S'])] * len(areas)


def disc_peaks(p, xy, a, b, offset=0.0):
    """never_found.peaks 'disc': the maximum within 40 m of both supports and the midpoint, moved by offset."""
    a, b, _, _, n = nf.frame(a, b)
    d = offset * n
    return rr.position_peaks(p, xy, np.array([a + d, (a + b) / 2 + d, b + d]), nf.DISC_M)


def weakest(disc):
    d = np.asarray([np.nan if v is None else v for v in disc], float)
    return float(d.min()) if np.isfinite(d).all() else None


def seed_median(x, y, keys):
    """Median over keys of x - y, skipping a key where either is missing. (median or None, pairs used)."""
    diffs = [x[k] - y[k] for k in keys if x.get(k) is not None and y.get(k) is not None]
    return (float(np.median(diffs)) if diffs else None), len(diffs)


def _mean(xs):
    return None if not xs or any(v is None for v in xs) else float(np.mean(xs))


def _ge(v, t):
    return v is not None and v >= t - TOL


def _lt(v, t):
    return v is not None and v < t - TOL


def _positive(xs):
    return sum(v is not None and v > 0 for v in xs)


def reading(d):
    """D4. d: {'S-U', 'S-A0', 'U-A0', 'S-U single': [five seed medians], 'omit': {area: [five medians of S-k - U]}}
    on the 112 shared G1 spans (single: the 39 single spans). The first reading that applies is returned."""
    D = {k: _mean(v) for k, v in d.items() if k != 'omit'}
    D_omit = {k: _mean(v) for k, v in d['omit'].items()}
    r = READING
    c1 = {'S-U': _ge(D['S-U'], r['setting']), 'S-U seeds': _positive(d['S-U']) >= r['positive_seeds'],
          'omit': bool(D_omit) and all(_ge(v, r['omit']) for v in D_omit.values()),
          'S-A0': _ge(D['S-A0'], r['setting_vs_A0'])}
    c2 = {'U-A0': _ge(D['U-A0'], r['amount']), 'U-A0 seeds': _positive(d['U-A0']) >= r['positive_seeds'],
          'S-U small': _lt(D['S-U'], r['amount_vs_setting'])}
    c3 = {'S-A0 small': _lt(D['S-A0'], r['weak']), 'U-A0 small': _lt(D['U-A0'], r['weak'])}
    n = 1 if all(c1.values()) else 2 if all(c2.values()) else 3 if all(c3.values()) else 4
    out = {'reading': n, 'D': D, 'D_omit': D_omit, 'conditions': {'1': c1, '2': c2, '3': c3}}
    if n == 1:
        single = D['S-U single']
        out['qualifier'] = ('specific to the setting' if single is not None and single <= D['S-U'] - r['specific'] + TOL
                            else 'general')
    return out


def recommend(n, g1, inner, off):
    """D5. g1, inner: {arm: [shortlisted spans per seed]}; off: {arm: pooled off-power km in the G1 shortlist}.
    Under reading 2 the recommended set is S and U together, which is not fitted, so S and U must each pass."""
    def checks(arm, vs_u):
        c = {'g1_vs_A0': sum(g1[arm]) - sum(g1['A0']) >= ADOPT['g1_vs_A0'],
             'inner_vs_A0': sum(inner[arm]) >= sum(inner['A0']),
             'off_power': off[arm] <= ADOPT['off_power_ratio'] * off['A0'] + TOL}
        if vs_u:
            c['g1_vs_U'] = sum(g1['S']) - sum(g1['U']) >= ADOPT['g1_vs_U']
        return c
    arms = {1: {'S': True}, 2: {'S': False, 'U': False}}.get(n, {})
    result = {a: checks(a, vs_u) for a, vs_u in arms.items()}
    met = bool(result) and all(all(c.values()) for c in result.values())
    return {'met': met, 'checks': result,
            'recommended': ({1: 'S', 2: 'S and U together'}[n] if met else None)}


# ---------- areas ----------

def cache_path(aid):
    return ROOT / CACHE_DIRS[aid.rsplit('_', 1)[0]] / f'{aid}.npz'


def has_cache(aid):
    prefix = aid.rsplit('_', 1)[0]
    return prefix in CACHE_DIRS and cache_path(aid).is_file()


def added_source(aid, max_neg):
    """A sampling source that reads one added area's cache when drawn and keeps only the drawn rows."""
    def get():
        with np.load(cache_path(aid)) as z:
            y = z['yP']
            x3, x4 = z['X3'], z['X4']
        return (lambda pts: np.concatenate([x3[pts[:, 0], pts[:, 1]], x4[pts[:, 0], pts[:, 1]]], axis=1)), y
    return get, max_neg


def dev_source(item):
    return (lambda: ((lambda pts: item['X'][pts[:, 0], pts[:, 1]]), item['yP'])), DEV_NEG


def fit_arm(items, fit_areas, arm, seed, predict_areas):
    """One fit: development areas in the given order, then the arm's added areas sorted. Predicts development areas
    only."""
    added, negs = arm_areas(arm)
    require(not set(predict_areas) & set(added) and set(predict_areas) <= set(items), 'Only development areas '
                                                                                         'may be predicted')
    sources = [dev_source(items[a]) for a in fit_areas] + [added_source(a, m) for a, m in zip(added, negs)]
    X, y, cells = matrix(sources, seed)
    clf = v4.hgb(seed).fit(X, y)
    c = list(range(X.shape[1]))
    maps = {a: pv4_refit.predict(clf, items[a], c) for a in predict_areas}
    return maps, {'samples': int(len(y)), 'positives': int((y == 1).sum()), 'columns': int(X.shape[1]),
                  'n_iter': int(clf.n_iter_), 'added': added, 'added_negatives': negs}, cells


def identical(maps, archived):
    for a, p in maps.items():
        q = archived[a]
        if p.shape != q.shape or not np.array_equal(np.isnan(p), np.isnan(q)) or not np.array_equal(p, q,
                                                                                                    equal_nan=True):
            return False
    return True


def all_areas():
    """WP0's 57 areas, with grid and transform read from each fresh area's s2.tif."""
    out = []
    for a in w0.areas():
        if 'transform' not in a:
            with rasterio.open(Path(a['dir']) / 's2.tif') as src:
                t = src.transform
                a = dict(a, transform=[t.a, t.b, t.c, t.d, t.e, t.f], shape=[src.height, src.width])
        out.append(a)
    return out


# ---------- Stage 0: pool ----------

def feature_medians(X, valid):
    v = X[valid]
    med = np.nanmedian(v, axis=0)
    q1, q3 = np.nanpercentile(v, [25, 75], axis=0)
    return med, q3 - q1


def pool(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    digests = {}

    def check(path, expected=None):
        d = sha(path)
        require(expected is None or d == expected, f'Input changed: {path}')
        digests[str(Path(path).resolve().relative_to(ROOT))] = d
        return path

    m = load(check(jc.WP0 / 'split_manifest.json', cs.PINNED['runs/jepa-wp0-20261225/split_manifest.json']))
    check(rr.REGISTRY, m['registry_sha256'])
    for rel, h in m['fresh_cohorts_sha256'].items():
        check(ROOT / rel / 'cohort.json', h)
    items = all_areas()
    by_id = {a['aoi_id']: a for a in items}
    index = {a['aoi_id']: w0.power_index(w0.osm(a)) for a in items}
    comps = w0.components(items, w0.link_areas(items, index))
    require(sorted(comps) == sorted(sorted(c['areas']) for c in m['components']), 'Components differ from WP0')
    dev = {a for a in by_id if by_id[a]['split'] == 'dev'}
    require(dev == set(m['partition_of_area']), 'Development areas differ from WP0')
    excluded, candidates = {}, []
    for c in comps:
        held = sorted(set(c) & dev)
        for a in c:
            if a in dev:
                continue
            if held:
                excluded[a] = f'component holds {", ".join(held)}'
            elif not has_cache(a):
                excluded[a] = 'no 218-feature cache'
            else:
                candidates.append(a)
    require(sorted(candidates) == sorted(EXPECT), f'Pool differs from the protocol: {sorted(candidates)}')
    require(sorted(a for a, r in excluded.items() if r == 'no 218-feature cache') == sorted(NO_CACHE),
            'Areas without a cache differ from the protocol')

    ref_names = None
    with np.load(check(v4.CACHE / 'dev_01.npz')) as z:
        ref_names = (list(z['n3']), list(z['n4']))
    refit = load(check(jc.REFIT / 'refit.json', rr.REFIT_SHA256))
    fold = refit['train_oof_fold']
    fold0 = sorted(a for a, k in fold.items() if k != 0)
    require(sorted(a for a, k in fold.items() if k == 0) == G1, 'Fold 0 differs from G1')
    dev_items = {a: x for a, x in zip(fold0 + G1, rr.training_items(fold0 + G1, refit))}
    dev_med = feature_medians(np.concatenate([dev_items[a]['X'][dev_items[a]['valid']] for a in fold0])[None],
                              np.ones((1, sum(int(dev_items[a]['valid'].sum()) for a in fold0)), bool))
    dev_boxes = {a: box(*by_id[a]['bounds']) for a in dev}

    def shift(med):
        iqr = dev_med[1]
        ok = iqr > 0
        s = np.full(med.shape, np.nan)
        s[ok] = (med[ok] - dev_med[0][ok]) / iqr[ok]
        names = ref_names[0] + ref_names[1]
        k = int(np.nanargmax(np.abs(s)))
        return {'median_abs_shift': float(np.nanmedian(np.abs(s))), 'features_abs_shift_gt_1': int(np.nansum(np.abs(s) > 1)),
                'largest': {'feature': str(names[k]), 'shift': float(s[k])}}

    counts, rows, medians = {}, [], {}
    for aid in sorted(candidates):
        a = by_id[aid]
        el = w0.osm(a)
        check(Path(a['dir']) / 'osm' / 'overpass_power.json')
        valid, _ = w0.valid_mask(a)
        spans = w0.eligible_spans(a, el, valid)
        ways = nf.power_ways(el)
        shared = sum(nf.corridor(s, ways)['corridor'] == 'shared' for s in spans)
        with np.load(check(cache_path(aid))) as z:
            names = (list(z['n3']), list(z['n4']))
            y, cv = z['yP'], z['valid']
            X = np.concatenate([z['X3'], z['X4']], axis=-1)
            t_cache = z['transform']
        require(names == ref_names, f'Feature names differ: {aid}')
        require(np.isfinite(X).any(axis=(0, 1)).all(), f'A feature column is entirely missing: {aid}')
        require(np.allclose(t_cache, a['transform'], rtol=0, atol=1e-6) and cv.shape == tuple(a['shape']),
                f'Cache grid differs: {aid}')
        with rasterio.open(Path(a['dir']) / 's2.tif') as src:
            affine = src.transform
        a3 = {'run': Path(a['dir']), 'manifest': load(check(Path(a['dir']) / 'manifest.json')), 'shape': cv.shape,
              'transform': affine, 'valid': cv}
        y3, _, _ = v3.labels_for_aoi(a3)
        require(np.array_equal(y3, y), f'yP differs from the v3 target recomputed from OSM: {aid}')
        halo = box(*a['bounds']).buffer(HALO_M, join_style='mitre')
        near = sorted(d for d, b in dev_boxes.items() if halo.intersects(b))
        require(not near, f'{aid} lies within 1 km of {near}')
        counts[aid] = (len(spans), int(shared), len({s['way'] for s in spans}), int((y == 1).sum()))
        require(counts[aid] == EXPECT[aid], f'Counts differ from the protocol: {aid} {counts[aid]} {EXPECT[aid]}')
        medians[aid] = shift(feature_medians(X, cv)[0])
        rows.append({'area': aid, 'spans': counts[aid][0], 'shared': counts[aid][1], 'ways': counts[aid][2],
                     'positives': counts[aid][3], 'valid_cells': int(cv.sum())})
        print(aid, counts[aid], medians[aid]['median_abs_shift'], flush=True)
        del X
    for aid in fold0 + G1:
        it = dev_items[aid]
        medians[aid] = shift(feature_medians(it['X'], it['valid'])[0])
    s, u, neither = select_arms(counts)
    require(s == ARMS_EXPECTED['S'] and u == ARMS_EXPECTED['U'], f'Arms differ from the protocol: {s} {u}')
    out.mkdir(parents=True)
    save(out / 'pool.json', {
        'created_utc': now(), 'source_commit': commit(), 'code_sha256': {c: sha(ROOT / c) for c in CODE},
        'protocol_sha256': sha(ROOT / PROTOCOL), 'inputs_sha256': digests, 'excluded': excluded, 'counts': rows,
        'arms': {'S': s, 'U': u, 'neither': neither,
                 'positives': {'S': sum(counts[a][3] for a in s), 'U': sum(counts[a][3] for a in u)},
                 'negatives': {'S': negatives(len(s)), 'U': negatives(len(u))}},
        'feature_shift_vs_fold0': medians,
        'feature_shift_note': 'descriptive only: (area median - pooled fold-0 median) / pooled fold-0 IQR, per '
                              'feature, over valid cells; the fold-0 and G1 rows are references',
        'checks_passed': True})
    print('S', s, 'U', u, 'neither', neither)


# ---------- inputs for reproduction and the run ----------

class Inputs(cs.Inputs):
    """The chain-significance inputs (Stage 2, refit, WP0, MOSS, released flags), plus the never-found spans, copies
    and A0 peaks, the training and inner P_v4 items and the pool caches."""

    def __init__(self, pool_rec):
        super().__init__()
        for rel, h in PINNED.items():
            self.check(ROOT / rel, h)
        for rel, h in pool_rec['inputs_sha256'].items():
            if 'cache' in rel and rel.endswith('.npz') and not rel.startswith('runs/linear-v4/'):
                self.check(ROOT / rel, h)
        refit = load(jc.REFIT / 'refit.json')
        self.fold = refit['train_oof_fold']
        self.train = sorted(self.parts['train'])
        self.inner = sorted(self.parts['inner_val'])
        self.fold0 = sorted(a for a in self.train if self.fold[a] != 0)
        require(sorted(a for a in self.train if self.fold[a] == 0) == G1, 'Fold 0 differs from G1')
        its = rr.training_items(self.train + self.inner, refit)
        self.items = {it['aid']: it for it in its}
        raw = load(ROOT / NF / 'measure/raw.json')
        with (ROOT / NF / 'prepare/settings.csv').open(newline='') as fh:
            ends = {r['key']: ([float(r['ax']), float(r['ay'])], [float(r['bx']), float(r['by'])])
                    for r in csv.DictReader(fh)}
        self.g1_spans = [dict(s, a=ends[s['key']][0], b=ends[s['key']][1]) for s in raw['spans'] if s['group'] == 'G1']
        self.copies = [c for c in raw['copies'] if c['area'] in G1]
        require(len(self.g1_spans) == 151 and sum(s["corridor"] == "shared" for s in self.g1_spans) == 112
                and sum(s["never_found"] for s in self.g1_spans) == 131, 'G1 spans differ from the never-found study')
        self.reg = {a['aoi_id']: a for a in load(rr.REGISTRY)['aois']}

    def xy(self, aid):
        e = self.reg[aid]
        return rr.cell_centres(tuple(e['shape']), e['transform'])


def g1_peaks(inp, maps):
    """{span key: disc}, {copy id: disc} on the G1 maps of one arm and seed."""
    sp, cp = {}, {}
    for aid in G1:
        p = np.asarray(maps[aid], np.float64)
        xy = inp.xy(aid)
        for s in (s for s in inp.g1_spans if s['area'] == aid):
            sp[s['key']] = nf.clean(disc_peaks(p, xy, s['a'], s['b']))
        src = {s['key']: s for s in inp.g1_spans}
        for c in (c for c in inp.copies if c['area'] == aid):
            s = src[c['source']]
            cp[c['id']] = nf.clean(disc_peaks(p, xy, s['a'], s['b'], c['offset']))
    return sp, cp


def score_areas(inp, maps, areas):
    """Per-span flags and area totals with the frozen search (chain arm B, equal to jepa_compare.score_map)."""
    flags, totals = {}, {}
    for aid in areas:
        item, power, hv, km2 = inp.context[aid]
        spans = inp.m['areas'][aid]['spans']
        if not spans:
            continue
        pieces, linked = cs.arm_paths('B', maps[aid], item['valid'], item['transform'], inp.search)
        res, extra = cs.score_paths(item, pieces, linked, spans, power, hv, km2, inp.search)
        table = cs.path_table(linked, pieces, extra, power, inp.search['tolerance_m'])
        for j, span in enumerate(spans):
            flags[f'{aid}:{inp.pair(span)}'] = {k: int(res[k][j]) for k in
                                                ('all', 'primary_stop', 'primary_stop_60m', 'primary_stop_unbridged')}
        totals[aid] = {**{k: res[k] for k in ('paths', 'candidate_km', 'primary_stop_km', 'off_power_km',
                                              'false_join_proxy')},
                       'bridges': sum(r.get('bridges', 0) for r in table if r['shortlisted']),
                       'bridge_km': sum(r.get('bridge_m', 0.0) for r in table if r['shortlisted']) / 1000}
    return flags, totals


# ---------- Stage 0: reproduce ----------

def reproduce(pool_dir, out):
    require(not out.exists(), f'Choose a new directory: {out}')
    rec = load(pool_dir / 'pool.json')
    require(rec.get('checks_passed') is True and rec['code_sha256'] == {c: sha(ROOT / c) for c in CODE},
            'Pool record missing, failed or from other code')
    inp = Inputs(rec)
    checks = {}

    # 1. The new fit path without added areas gives the seed-0 fold-0 and inner maps.
    with np.load(inp.map_file(0, 'train')) as z:
        arch_train = {a: z[a] for a in G1}
    with np.load(inp.map_file(0, 'inner_val')) as z:
        arch_inner = {a: z[a] for a in inp.inner}
    maps, info, _ = fit_arm(inp.items, inp.fold0, 'A0', 0, G1)
    require(identical(maps, arch_train), 'Fold 0 without added areas differs from the archived A0 seed-0 map')
    checks['fold0_A0_s0'] = dict(info, identical=True)
    maps, info, _ = fit_arm(inp.items, inp.train, 'A0', 0, inp.inner)
    require(identical(maps, arch_inner), 'The final fit without added areas differs from the archived inner map')
    checks['final_A0_s0'] = dict(info, identical=True)
    print('A0 seed 0 reproduced: fold 0 and the final fit', flush=True)

    # 2. Development rows of every planned fit equal jepa_compare.sample_points for that seed.
    ys = {}
    for a in sorted({x for arm in ('S', 'U') for x in arm_areas(arm)[0]}):
        with np.load(cache_path(a)) as z:
            ys[a] = z['yP']
    rows = {}
    for fit_name, areas in (('fold_0', inp.fold0), ('final', inp.train)):
        idx_items = [inp.items[a] for a in areas]
        for seed in SEEDS:
            ref = jc.sample_points(idx_items, range(len(areas)), seed=seed)
            for arm in ['S', 'U'] + [f'S-{k}' for k in ARMS_EXPECTED['S']]:
                if fit_name == 'final' and arm not in ('S', 'U'):
                    continue
                added, negs = arm_areas(arm)
                rng = np.random.default_rng(seed)
                dev_pts = [draw(it['yP'], DEV_NEG, rng) for it in idx_items]
                add_pts = [draw(ys[a], m, rng) for a, m in zip(added, negs)]
                require(all(np.array_equal(p, q) for p, q in zip(dev_pts, ref)),
                        f'Development rows differ: {fit_name} {arm} seed {seed}')
                rows[f'{fit_name}/{arm}/s{seed}'] = {
                    'development_rows': int(sum(len(p) for p in dev_pts)),
                    'added_positives': int(sum(int((ys[a][p[:, 0], p[:, 1]] == 1).sum()) for a, p in zip(added, add_pts))),
                    'added_negatives': int(sum(int((ys[a][p[:, 0], p[:, 1]] == 0).sum()) for a, p in zip(added, add_pts)))}
    checks['development_rows_equal'] = True
    print('development rows equal for every planned fit', flush=True)

    # 3. Disc peaks and scoring on A0 seeds 0-4 equal the never-found raw values and the Stage 2 flags.
    raw = load(ROOT / NF / 'measure/raw.json')
    ref_sp = {s['key']: s['maps'] for s in raw['spans'] if s['group'] == 'G1'}
    ref_cp = {c['id']: c['maps'] for c in raw['copies'] if c['area'] in G1}
    counts = {}
    for seed in SEEDS:
        label = f'A0_s{seed}'
        with np.load(inp.map_file(seed, 'train')) as z:
            tm = {a: z[a] for a in G1}
        with np.load(inp.map_file(seed, 'inner_val')) as z:
            im = {a: z[a] for a in inp.inner}
        sp, cp = g1_peaks(inp, tm)
        require(all(sp[k] == ref_sp[k][label]['disc'] for k in sp), f'Span peaks differ: {label}')
        require(all(cp[k] == ref_cp[k][label]['disc'] for k in cp), f'Copy peaks differ: {label}')
        for part, maps, areas in (('train', tm, G1), ('inner_val', im, inp.inner)):
            fl, _ = score_areas(inp, maps, areas)
            for key, f in fl.items():
                aid, pair = key.split(':')
                r = inp.released[label, part, aid, pair]
                require((int(r['all']), int(r['primary_stop'])) == (f['all'], f['primary_stop']),
                        f'Flags differ from Stage 2: {label} {part} {key}')
            counts[f'{label}/{part}'] = {'candidates': sum(f['all'] for f in fl.values()),
                                         'shortlisted': sum(f['primary_stop'] for f in fl.values())}
        print(label, 'peaks and flags reproduced', counts[f'{label}/train'], counts[f'{label}/inner_val'], flush=True)
    checks['peaks_and_flags'] = {'span_peaks': len(sp), 'copy_peaks': len(cp), 'counts': counts}
    out.mkdir(parents=True)
    save(out / 'reproduce.json', {'created_utc': now(), 'source_commit': commit(),
                                  'code_sha256': {c: sha(ROOT / c) for c in CODE},
                                  'protocol_sha256': sha(ROOT / PROTOCOL), 'pool_sha256': sha(pool_dir / 'pool.json'),
                                  'inputs_sha256': inp.digests, 'checks': checks, 'planned_rows': rows,
                                  'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
                                  'reproduced': True,
                                  'note': 'No fit with an added area was run. No outer map was opened.'})


# ---------- Stage 1: freeze and run ----------

def uncommitted():
    r = subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests', PROTOCOL], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def freeze(pool_dir, rep, out):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = uncommitted()
    require(not dirty, f'Commit the code and protocol before freezing:\n{dirty}')
    code = {c: sha(ROOT / c) for c in CODE}
    prec, rrec = load(pool_dir / 'pool.json'), load(rep / 'reproduce.json')
    require(rrec.get('reproduced') is True and rrec['pool_sha256'] == sha(pool_dir / 'pool.json'),
            'Stage 0 did not reproduce, or used another pool record')
    require(prec['code_sha256'] == code and rrec['code_sha256'] == code, 'Code changed since Stage 0')
    inp = Inputs(prec)
    out.mkdir(parents=True)
    save(out / 'freeze.json', {
        'created_utc': now(), 'source_commit': commit(), 'code_sha256': code,
        'protocol_sha256': sha(ROOT / PROTOCOL),
        'protocol_matches_approved_revision': sha(ROOT / PROTOCOL) == APPROVED_PROTOCOL_SHA256,
        'pool_sha256': sha(pool_dir / 'pool.json'), 'pool_dir': str(pool_dir.resolve()),
        'reproduce_sha256': sha(rep / 'reproduce.json'), 'inputs_sha256': inp.digests,
        'arms': ARMS_EXPECTED, 'reading': READING, 'adopt': ADOPT})


def claim(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, 'w') as fh:
        fh.write(text)


def jobs():
    out = []
    for seed in SEEDS:
        out += [('fold_0', arm, seed) for arm in ['S', 'U'] + [f'S-{k}' for k in ARMS_EXPECTED['S']]]
        out += [('final', arm, seed) for arm in ('S', 'U')]
    return out


def run(frz, out):
    rec = load(frz / 'freeze.json')
    require(rec['code_sha256'] == {c: sha(ROOT / c) for c in CODE}, 'Code changed since the freeze')
    require(not out.exists(), f'Choose a new directory: {out}')
    claim(frz / MARKER, f'run started {now()} from freeze {sha(frz / "freeze.json")}\n')
    inp = Inputs(load(Path(rec['pool_dir']) / 'pool.json'))
    require(inp.digests == rec['inputs_sha256'], 'Inputs changed since the freeze')
    (out / 'maps').mkdir(parents=True)
    units = {}
    for fit_name, arm, seed in jobs():
        areas, predict = (inp.fold0, G1) if fit_name == 'fold_0' else (inp.train, inp.inner)
        maps, info, _ = fit_arm(inp.items, areas, arm, seed, predict)
        name = f'{fit_name}_{arm}_s{seed}.npz'
        np.savez_compressed(out / 'maps' / name, **maps)
        units[name] = dict(info, sha256=sha(out / 'maps' / name))
        print(name, info['samples'], flush=True)
    save(out / 'fits.json', {'created_utc': now(), 'freeze_sha256': sha(frz / 'freeze.json'), 'units': units,
                             'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}})

    raw = {'g1': {}, 'inner': {}}
    for seed in SEEDS:
        with np.load(inp.map_file(seed, 'train')) as z:
            a0 = {a: z[a] for a in G1}
        with np.load(inp.map_file(seed, 'inner_val')) as z:
            a0i = {a: z[a] for a in inp.inner}
        sources = {'A0': (a0, a0i)}
        for arm in ['S', 'U'] + [f'S-{k}' for k in ARMS_EXPECTED['S']]:
            with np.load(out / 'maps' / f'fold_0_{arm}_s{seed}.npz') as z:
                g = {a: z[a] for a in G1}
            i = None
            if arm in ('S', 'U'):
                with np.load(out / 'maps' / f'final_{arm}_s{seed}.npz') as z:
                    i = {a: z[a] for a in inp.inner}
            sources[arm] = (g, i)
        for arm, (g, i) in sources.items():
            sp, cp = g1_peaks(inp, g)
            fl, tot = score_areas(inp, g, G1)
            raw['g1'][f'{arm}/s{seed}'] = {'span_disc': sp, 'copy_disc': cp, 'flags': fl, 'totals': tot}
            if i is not None:
                fl, tot = score_areas(inp, i, inp.inner)
                raw['inner'][f'{arm}/s{seed}'] = {'flags': fl, 'totals': tot}
        print('seed', seed, 'measured', flush=True)
    save(out / 'raw.json', {'note': 'raw disc peaks, flags and totals, saved before any difference or reading', **raw})
    summary = summarise(raw, inp.g1_spans, inp.copies)
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'freeze_sha256': sha(frz / 'freeze.json'),
                                'raw_sha256': sha(out / 'raw.json'), **summary})
    save(out / 'result.json', {'freeze_sha256': sha(frz / 'freeze.json'),
                               'outputs_sha256': {f: sha(out / f) for f in ('fits.json', 'raw.json', 'summary.json')},
                               'reading': summary['reading']['reading'],
                               'recommendation_met': summary['recommendation']['met']})
    print('reading', summary['reading'], 'recommendation', summary['recommendation'])


def summarise(raw, spans, copies):
    groups = {'shared': [s['key'] for s in spans if s['corridor'] == 'shared'],
              'single': [s['key'] for s in spans if s['corridor'] == 'single'],
              'never_found': [s['key'] for s in spans if s['never_found']],
              'all': [s['key'] for s in spans]}
    arms = sorted({k.split('/')[0] for k in raw['g1']})
    w = {k: {key: weakest(d) for key, d in v['span_disc'].items()} for k, v in raw['g1'].items()}

    def meds(x, y, group):
        return [seed_median(w[f'{x}/s{s}'], w[f'{y}/s{s}'], groups[group])[0] for s in SEEDS]

    d = {'S-U': meds('S', 'U', 'shared'), 'S-A0': meds('S', 'A0', 'shared'), 'U-A0': meds('U', 'A0', 'shared'),
         'S-U single': meds('S', 'U', 'single'),
         'omit': {k: meds(f'S-{k}', 'U', 'shared') for k in ARMS_EXPECTED['S']}}
    rd = reading(d)
    secondary = {f'{x}-{y}/{g}': meds(x, y, g) for x, y in (('S', 'U'), ('S', 'A0'), ('U', 'A0'))
                 for g in ('single', 'never_found', 'all')}
    src = {s['key']: s for s in spans}
    shares, auc = {}, {}
    for k, v in raw['g1'].items():
        for g, keys in groups.items():
            ds = [v['span_disc'][key] for key in keys]
            ok = [x for x in ds if all(e is not None for e in x)]
            shares[f'{k}/{g}'] = {'ge_0.4': sum(min(x) >= 0.4 for x in ok), 'ge_0.6': sum(min(x) >= 0.6 for x in ok),
                                  'spans': len(keys)}
        cvals = [(c['area'], weakest(v['copy_disc'][c['id']])) for c in copies]
        for g in ('never_found', 'all'):
            auc[f'{k}/{g}'] = nf.within_area_auc([(src[key]['area'], w[k][key]) for key in groups[g]], cvals)[0]
    g1 = {a: [sum(f['primary_stop'] for f in raw['g1'][f'{a}/s{s}']['flags'].values()) for s in SEEDS] for a in arms}
    g1_all = {a: [sum(f['all'] for f in raw['g1'][f'{a}/s{s}']['flags'].values()) for s in SEEDS] for a in arms}
    inner_arms = sorted({k.split('/')[0] for k in raw['inner']})
    inner = {a: [sum(f['primary_stop'] for f in raw['inner'][f'{a}/s{s}']['flags'].values()) for s in SEEDS]
             for a in inner_arms}
    inner_all = {a: [sum(f['all'] for f in raw['inner'][f'{a}/s{s}']['flags'].values()) for s in SEEDS]
                 for a in inner_arms}
    off = {a: sum(t['off_power_km'] for s in SEEDS for t in raw['g1'][f'{a}/s{s}']['totals'].values()) for a in arms}
    bridges = {a: {'count': sum(t['bridges'] for s in SEEDS for t in raw['g1'][f'{a}/s{s}']['totals'].values()),
                   'km': sum(t['bridge_km'] for s in SEEDS for t in raw['g1'][f'{a}/s{s}']['totals'].values())}
               for a in arms}
    return {'reading': rd, 'seed_medians': d, 'secondary_seed_medians': secondary,
            'recommendation': recommend(rd['reading'], g1, inner, off),
            'g1_shortlisted': g1, 'g1_candidates': g1_all, 'inner_shortlisted': inner, 'inner_candidates': inner_all,
            'g1_off_power_km': off, 'g1_shortlist_bridges': bridges, 'weakest_shares': shares, 'q2_auc': auc,
            'note': 'The never-found spans are reported but never decide. Spans are summed over seeds 0-4.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('pool').add_argument('--out', type=Path, required=True)
    f = sub.add_parser('reproduce')
    f.add_argument('--pool', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--pool', type=Path, required=True)
    f.add_argument('--reproduce', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('run')
    f.add_argument('--freeze', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'pool':
        pool(args.out)
    elif args.cmd == 'reproduce':
        reproduce(args.pool, args.out)
    elif args.cmd == 'freeze':
        freeze(args.pool, args.reproduce, args.out)
    else:
        run(args.freeze, args.out)


if __name__ == '__main__':
    main()
