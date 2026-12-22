"""Power v6: Stage B for the >= 110 kV target (tasks/power-hv-v6-decision-rules.md).

    python -m subgrid.power_hv develop --out runs/power-hv-20261221/develop
    python -m subgrid.power_hv test --protocol tasks/power-hv-v6-protocol.json --out runs/power-hv-20261221/test

``develop`` compares the eight pre-declared configurations by leaving one spent large v5 area out at a time.
``test`` applies the frozen protocol and the frozen v5 comparator to the fresh areas, once.
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from threadpoolctl import threadpool_limits

from subgrid import linear_v4 as v4, linear_v5 as v5
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.power_metrics import dev_items, maps_for

RES = v4.RES
TAUS = [round(0.1 * i, 1) for i in range(1, 10)]
FACTORS = {'W': (150.0, 300.0), 'T': ('y5', 'yhv'), 'D': ('dev29', 'dev29+large')}
V5_CONFIG = {'W': 150.0, 'T': 'y5', 'D': 'dev29'}
SPENT = v5.TEST_IDS


# ---------- candidates and features ----------

def candidates(it, maps, width):
    las_p, pv4, power = maps
    args = it['valid'], it['transform']
    base = [s for s in v5.extract_nms(las_p, *args, keep_all=True) if s['nfa_log10'] < 8]
    extra = [s for p in (pv4, power) for s in v4.extract_lines(p, *args, keep_all=True, max_width=width)
             if s['nfa_log10'] < 8]
    return v5.dedupe_union(base, extra, it)


def hv_truth(seg, it, y5):
    """Split the v5 'power' truth into power_hv / power_mv by the majority of power samples."""
    if y5 != 'power':
        return y5
    ln = seg['geom']
    s = np.arange(RES / 2, ln.length, RES) if ln.length > RES else np.array([ln.length / 2])
    lab, inside = v4.sample_class(it, shapely.get_coordinates(shapely.line_interpolate_point(ln, s)))
    lab = lab[inside]
    return 'power_hv' if (lab == 1).sum() >= (lab == 2).sum() else 'power_mv'


def area_table(it, maps, width):
    segs = candidates(it, maps, width)
    names, x, rows = v5.segment_table([it], [segs], [maps[0]], {'pP_v4': [maps[1]], 'pPOW': [maps[2]]},
                                      extended=False)
    for r in rows:
        r['yhv'] = hv_truth(segs[r['idx']], it, r['y'])
        r['y5'] = r['y']
    return names, x, rows, segs


# ---------- scoring ----------

def counts(it, segs, refs=None):
    """Per-area counts for the hv target and the v5 all-power target."""
    refs = refs if refs is not None else v4.ref_samples(it)
    grid = v4.rasterise_lines([s['geom'] for s in segs], it) if segs else np.zeros(it['shape'], bool)
    d = ndimage.distance_transform_edt(~grid) * RES if grid.any() else np.full(it['shape'], np.inf)
    out = {}
    for c, name in ((1, 'hv'), (2, 'mv')):
        rc = np.asarray(refs[c], int).reshape(-1, 2)
        out[f'n_{name}'] = len(rc)
        out[f'hit_{name}'] = int((d[rc[:, 0], rc[:, 1]] <= v4.TOL[c]).sum()) if len(rc) else 0
    lab = np.zeros(0, int)
    if segs:
        xy = [shapely.get_coordinates(shapely.line_interpolate_point(s['geom'], np.arange(RES / 2, s['geom'].length, RES)))
              for s in segs if s['geom'].length >= RES]
        if xy:
            lab, inside = v4.sample_class(it, np.vstack(xy))
            lab = lab[inside]
    out.update(n_det=int(len(lab)), det_hv=int((lab == 1).sum()), det_power=int(np.isin(lab, (1, 2)).sum()),
               area_km2=float(it['valid'].size * (RES / 1000) ** 2))
    return out


def metrics(rows):
    t = Counter()
    for r in rows:
        t.update(r)

    def f(c, k):
        return None if c is None or k is None else (2 * c * k / (c + k) if c + k else 0.0)
    C = t['hit_hv'] / t['n_hv'] if t['n_hv'] else None
    K = t['det_hv'] / t['n_det'] if t['n_det'] else 0.0
    Cp = (t['hit_hv'] + t['hit_mv']) / (t['n_hv'] + t['n_mv']) if t['n_hv'] + t['n_mv'] else None
    Kp = t['det_power'] / t['n_det'] if t['n_det'] else 0.0
    return {'C_hv': C, 'K_hv': K, 'F_hv': f(C, K), 'C_power': Cp, 'K_power': Kp, 'F_power': f(Cp, Kp),
            'C_mv': t['hit_mv'] / t['n_mv'] if t['n_mv'] else None,
            'unmatched_km_km2': (t['n_det'] - t['det_power']) * RES / 1000 / t['area_km2'] if t['area_km2'] else None,
            'detected_km': t['n_det'] * RES / 1000, **{k: t[k] for k in sorted(t)}}


def fit(x, rows, target):
    y = np.array([r[target] for r in rows])
    clf = v5.stage_b_clf().fit(x, y)
    return clf


def proba(clf, x, target):
    cls = 'power' if target == 'y5' else 'power_hv'
    return clf.predict_proba(x)[:, list(clf.classes_).index(cls)]


def select(segs, rows, p, tau):
    keep = {r['idx'] for r, q in zip(rows, p) if q >= tau}
    return [s for j, s in enumerate(segs) if j in keep]


def paired_bootstrap(a_rows, b_rows, n=10000, seed=20261221):
    """Resample areas; pooled F_hv of each method and their difference."""
    rng = np.random.default_rng(seed)
    k = len(a_rows)
    keys = ('hit_hv', 'n_hv', 'det_hv', 'n_det')
    A = np.array([[r[q] for q in keys] for r in a_rows], float)
    B = np.array([[r[q] for q in keys] for r in b_rows], float)

    def F(M):
        C = M[..., 0] / M[..., 1]
        K = np.divide(M[..., 2], M[..., 3], out=np.zeros_like(M[..., 2]), where=M[..., 3] > 0)
        return np.divide(2 * C * K, C + K, out=np.zeros_like(C), where=(C + K) > 0)
    idx = rng.integers(0, k, size=(n, k))
    fa, fb = F(A[idx].sum(1)), F(B[idx].sum(1))
    d = fa - fb
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    return {'F_a_95': q(fa), 'F_b_95': q(fb), 'dF_95': q(d), 'dF_point': float(F(A.sum(0)) - F(B.sum(0))),
            'n_replicates': n, 'seed': seed, 'n_areas': k}


# ---------- development ----------

def develop(a):
    a.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    frozen = load(v5.OUT / 'results_test_v5.json')
    large = v5.load_test_items()
    refs = {it['aid']: v4.ref_samples(it) for it in large}
    lmaps = {it['aid']: maps_for(it['aid'], False) for it in large}
    tables = {}
    for W in FACTORS['W']:
        dn, dx, drows = None, [], []
        for it in dev_items():
            names, x, rows, _ = area_table(it, maps_for(it['aid'], True), W)
            dn = dn or names
            if names != dn:
                raise ValueError('feature columns differ')
            dx.append(x)
            drows += rows
        L = {}
        for it in large:
            names, x, rows, segs = area_table(it, lmaps[it['aid']], W)
            if names != dn:
                raise ValueError('feature columns differ')
            L[it['aid']] = (x, rows, segs)
        tables[W] = (np.vstack(dx), drows, L)
        print(now(), f'W={W:g}: {len(drows)} development rows,',
              {k: len(v[1]) for k, v in L.items()}, 'large-area rows', flush=True)
    items = {it['aid']: it for it in large}
    res = {'configs': {}, 'created_utc': now()}
    with threadpool_limits(limits=4):
        for W, T, D in itertools.product(*FACTORS.values()):
            key = f'W{W:g}_{T}_{D}'
            dx, drows, L = tables[W]
            per_tau = {tau: [] for tau in TAUS}
            for held in SPENT:
                x, rows = [dx], list(drows)
                if D == 'dev29+large':
                    for other in SPENT:
                        if other != held:
                            x.append(L[other][0])
                            rows += L[other][1]
                clf = fit(np.vstack(x), rows, T)
                hx, hrows, hsegs = L[held]
                p = proba(clf, hx, T)
                for tau in TAUS:
                    per_tau[tau].append(counts(items[held], select(hsegs, hrows, p, tau), refs[held]) | {'aid': held})
            scores = {tau: metrics([{k: v for k, v in r.items() if k != 'aid'} for r in per_tau[tau]]) for tau in TAUS}
            best = max(s['F_hv'] for s in scores.values())
            tau_star = max(t for t in TAUS if scores[t]['F_hv'] >= best - 0.005)
            res['configs'][key] = {'W': W, 'T': T, 'D': D, 'tau_star': tau_star, 'F_hv_star': scores[tau_star]['F_hv'],
                                   'scores': {str(t): scores[t] for t in TAUS},
                                   'per_area_at_tau_star': per_tau[tau_star],
                                   'per_area_at_0.5': per_tau[0.5]}
            print(now(), key, 'tau*', tau_star, 'F_hv %.4f C %.3f K %.3f' % (
                scores[tau_star]['F_hv'], scores[tau_star]['C_hv'], scores[tau_star]['K_hv']),
                '| @0.5 F_hv %.4f' % scores[0.5]['F_hv'], flush=True)
    # Reproduction check: v5 configuration at 0.5 must equal the frozen primary output on the spent areas.
    v5key = 'W150_y5_dev29'
    W, (dx, drows, L) = 150.0, tables[150.0]
    clf = fit(dx, drows, 'y5')
    for aid in SPENT:
        x, rows, segs = L[aid]
        mine = select(segs, rows, proba(clf, x, 'y5'), 0.5)
        frozen_f = load(v5.OUT / 'test_segments' / f'{aid}_epsg3301.geojson')['features']
        geoms = [f['geometry']['coordinates'] for f in frozen_f if f['properties']['output'] == 'v5_stageB_power@p0.5']
        if len(geoms) != len(mine) or any(not np.allclose(g, s['geom'].coords) for g, s in zip(geoms, mine)):
            raise ValueError(f'v5 reproduction failed for {aid}')
    res['v5_reproduced'] = True
    v5_pooled = res['configs'][v5key]['scores']['0.5']
    old = frozen['lines']['v5_stageB_power@p0.5']
    if abs(v5_pooled['F_power'] - old['f_power']) > 1e-9:
        raise ValueError('all-power F differs from the frozen v5 result')
    # choice rule
    cfg = res['configs']
    top = max(c['F_hv_star'] for c in cfg.values())
    nchg = lambda c: sum(c[k] != V5_CONFIG[k] for k in V5_CONFIG)
    tied = [k for k, c in cfg.items() if c['F_hv_star'] >= top - 0.01]
    chosen = sorted(tied, key=lambda k: (nchg(cfg[k]), -cfg[k]['F_hv_star']))[0]
    res['choice'] = {'chosen': chosen, 'best_F_hv': top, 'tied_within_0.01': tied, 'n_changes': nchg(cfg[chosen]),
                     'tau_star': cfg[chosen]['tau_star']}
    res.update(python=platform.python_version(), revision=commit(), source_sha256=sha(__file__),
               rules_sha256=sha(v5.ROOT / 'tasks' / 'power-hv-v6-decision-rules.md'),
               elapsed_s=round(time.monotonic() - t0, 1))
    save(a.out / 'develop.json', res)
    print('choice', res['choice'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('develop')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('test')
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'develop':
        develop(a)
    else:
        from subgrid.power_hv_test import test
        test(a)


if __name__ == '__main__':
    main()
