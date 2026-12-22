"""Power v7 development: a completeness floor, then maximum correctness (tasks/power-hv-v7-floor-rules.md).

    python -m subgrid.power_hv_floor develop --out runs/power-hv-20261221/floor
    python -m subgrid.power_hv_floor freeze --out tasks/power-hv-v7-protocol.json
    python -m subgrid.power_hv_floor test --protocol tasks/power-hv-v7-protocol.json --out runs/power-hv-20261222/test

``develop`` leaves one of the 12 spent areas out at a time (4 v5 test areas + 8 fresh v6 areas), for the eight v6
configurations and thresholds 0.05-0.95, then applies the floor rule. ``freeze`` writes the v7 test protocol
(tasks/power-hv-v7-test-rules.md) before fresh-area acquisition; ``test`` applies it to the v7 fresh areas, once.
"""
from __future__ import annotations

import argparse
import itertools
import platform
import time
from pathlib import Path

import numpy as np
from shapely.geometry import mapping
from threadpoolctl import threadpool_limits

from subgrid import linear_v4 as v4, linear_v5 as v5
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.power_hv import FACTORS, V5_CONFIG, area_table, counts, fit, metrics, proba, select
from subgrid.power_hv_test import fresh_items, fresh_maps
from subgrid.power_metrics import dev_items, maps_for

RULES = v5.ROOT / 'tasks' / 'power-hv-v7-floor-rules.md'
TEST_RULES = v5.ROOT / 'tasks' / 'power-hv-v7-test-rules.md'
TEST = v5.ROOT / 'runs' / 'power-hv-20261221' / 'test'
FLOOR = v5.ROOT / 'runs' / 'power-hv-20261221' / 'floor' / 'floor.json'
V6_FRESH = v5.ROOT / 'runs' / 'power-hv-20261221' / 'fresh'
V7_FRESH = v5.ROOT / 'runs' / 'power-hv-20261222' / 'fresh'
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
FLOOR_GAP = 0.03
STRATA = {'test_v5_01': '>=220 kV', 'test_v5_02': '110 kV', 'test_v5_03': '>=220 kV', 'test_v5_04': '110 kV'}
strip = lambda rows: [{k: v for k, v in r.items() if k not in ('aid', 'stratum')} for r in rows]


def spent_items():
    items, maps = [], {}
    for it in v5.load_test_items():
        it['stratum'] = STRATA[it['aid']]
        items.append(it)
        maps[it['aid']] = maps_for(it['aid'], False)
    for it in fresh_items(V6_FRESH):
        items.append(it)
        maps[it['aid']] = fresh_maps(it['aid'], V6_FRESH)
    return items, maps


def choose(scores, cfg, floor):
    """scores[key][tau] -> metrics. Highest K_hv with C_hv >= floor; ties within 0.01 K."""
    nchg = lambda k: sum(cfg[k][q] != V5_CONFIG[q] for q in V5_CONFIG)
    adm = [(k, t) for k in scores for t in TAUS if scores[k][t]['C_hv'] >= floor]
    if not adm:
        return None
    best = max(scores[k][t]['K_hv'] for k, t in adm)
    tied = [(k, t) for k, t in adm if scores[k][t]['K_hv'] >= best - 0.01]
    k, t = sorted(tied, key=lambda p: (nchg(p[0]), -scores[p[0]][p[1]]['C_hv'], -p[1]))[0]
    return {'config': k, 'tau': t, 'n_changes': nchg(k), 'best_K_hv': best, 'n_admissible': len(adm),
            'tied_within_0.01': [f'{a}@{b}' for a, b in tied], **{q: scores[k][t][q] for q in
                                                                    ('C_hv', 'K_hv', 'F_hv', 'detected_km')}}


def develop(a):
    a.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    items, maps = spent_items()
    ids = [it['aid'] for it in items]
    refs = {it['aid']: v4.ref_samples(it) for it in items}
    byid = {it['aid']: it for it in items}
    tables = {}
    for W in FACTORS['W']:
        dn, dx, drows = None, [], []
        for it in dev_items():
            names, x, rows, _ = area_table(it, maps_for(it['aid'], True), W)
            dn = dn or names
            dx.append(x)
            drows += rows
        S = {}
        for it in items:
            names, x, rows, segs = area_table(it, maps[it['aid']], W)
            if names != dn:
                raise ValueError('feature columns differ')
            S[it['aid']] = (x, rows, segs)
        tables[W] = (np.vstack(dx), drows, S)
        print(now(), f'W={W:g}: {len(drows)} development rows; spent rows',
              {k: len(v[1]) for k, v in S.items()}, flush=True)
    cfg, scores, per_area = {}, {}, {}
    with threadpool_limits(limits=4):
        for W, T, D in itertools.product(*FACTORS.values()):
            key = f'W{W:g}_{T}_{D}'
            cfg[key] = {'W': W, 'T': T, 'D': D}
            dx, drows, S = tables[W]
            per_tau = {t: [] for t in TAUS}
            fixed = fit(dx, drows, T) if D == 'dev29' else None
            for held in ids:
                if fixed is None:
                    x, rows = [dx], list(drows)
                    for other in ids:
                        if other != held:
                            x.append(S[other][0])
                            rows += S[other][1]
                    clf = fit(np.vstack(x), rows, T)
                else:
                    clf = fixed
                hx, hrows, hsegs = S[held]
                p = proba(clf, hx, T)
                for t in TAUS:
                    per_tau[t].append(counts(byid[held], select(hsegs, hrows, p, t), refs[held])
                                      | {'aid': held, 'stratum': byid[held]['stratum']})
            scores[key] = {t: metrics(strip(per_tau[t])) for t in TAUS}
            per_area[key] = per_tau
            print(now(), key, ' '.join(f"{t}:{scores[key][t]['C_hv']:.3f}/{scores[key][t]['K_hv']:.3f}"
                                       for t in TAUS[::2]), flush=True)
    # reproduction checks for v5 at 0.5
    v5key = 'W150_y5_dev29'
    dx, drows, S = tables[150.0]
    clf = fit(dx, drows, 'y5')
    for aid in v5.TEST_IDS:
        x, rows, segs = S[aid]
        mine = select(segs, rows, proba(clf, x, 'y5'), 0.5)
        ff = load(v5.OUT / 'test_segments' / f'{aid}_epsg3301.geojson')['features']
        geoms = [f['geometry']['coordinates'] for f in ff if f['properties']['output'] == 'v5_stageB_power@p0.5']
        if len(geoms) != len(mine) or any(not np.allclose(g, s['geom'].coords) for g, s in zip(geoms, mine)):
            raise ValueError(f'v5 reproduction failed for {aid}')
    tres = load(TEST / 'results.json')
    keys = ('hit_hv', 'n_hv', 'det_hv', 'n_det')
    for r in per_area[v5key][0.5]:
        if r['aid'].startswith('fresh_hv'):
            if any(r[k] != tres['per_area']['v5'][r['aid']][k] for k in keys):
                raise ValueError(f"v5 counts differ from the v6 test for {r['aid']}")
    c_ref = scores[v5key][0.5]['C_hv']
    res = {'rules_sha256': sha(RULES), 'areas': ids, 'taus': TAUS, 'configs': cfg,
           'reference': {'C_ref': c_ref, 'floor': c_ref - FLOOR_GAP, 'v5@0.5': scores[v5key][0.5],
                         'v6 (v5@0.8)': scores[v5key][0.8]},
           'choice': choose(scores, cfg, c_ref - FLOOR_GAP),
           'descriptive_other_floors': {f'C_ref-{g:.2f}': choose(scores, cfg, c_ref - g) for g in (0.05, 0.0)},
           'scores': {k: {str(t): v for t, v in s.items()} for k, s in scores.items()},
           'v5_reproduced': True}
    ch = res['choice']
    sel = per_area[ch['config']][ch['tau']]
    ref5 = per_area[v5key][0.5]
    v6 = per_area[v5key][0.8]
    res['per_area'] = {r['aid']: {'stratum': r['stratum'], 'chosen': metrics(strip([r])), 'v5@0.5': metrics(strip([q])),
                                  'v6': metrics(strip([w]))} for r, q, w in zip(sel, ref5, v6)}
    res['by_stratum'] = {s: {n: metrics(strip([r for r in rows if r['stratum'] == s]))
                             for n, rows in (('chosen', sel), ('v5@0.5', ref5), ('v6', v6))}
                         for s in ('>=220 kV', '110 kV')}
    res.update(created_utc=now(), python=platform.python_version(), revision=commit(), source_sha256=sha(__file__),
               elapsed_s=round(time.monotonic() - t0, 1))
    save(a.out / 'floor.json', res)
    print('reference', {k: round(v, 4) for k, v in res['reference'].items() if isinstance(v, float)})
    print('choice', ch)
    print('other floors', res['descriptive_other_floors'])


def freeze(a):
    """Write the v7 test protocol (rules section 4, step 2): before any v7 fresh-area imagery exists."""
    if a.out.exists():
        raise FileExistsError(a.out)
    if any((V7_FRESH / d).exists() for d in ('aois', 'cache', 'labels', 'pred')):
        raise ValueError('v7 fresh-area data already exist; the protocol must be frozen before acquisition')
    f = load(FLOOR)
    ch = f['choice']
    cohort = load(V7_FRESH / 'cohort.json')
    P = {'frozen_utc': now(),
         'decided_by': 'tasks/power-hv-v7-test-rules.md applied to runs/power-hv-20261221/floor/floor.json; '
                       'no v7 fresh-area imagery, labels or outputs existed',
         'rules_sha256': sha(TEST_RULES), 'floor_rules_sha256': sha(RULES), 'floor_sha256': sha(FLOOR),
         'fresh_cohort': str((V7_FRESH / 'cohort.json').relative_to(v5.ROOT)),
         'fresh_cohort_sha256': sha(V7_FRESH / 'cohort.json'),
         'fresh_areas': {e['aoi_id']: e['stratum'] for e in cohort['aois']},
         'target': 'power_hv (>= 110 kV); C_hv over hv reference samples (40 m); K_hv = detection samples matched '
                   'to power_hv / all valid detection samples',
         'v7_config': f['configs'][ch['config']], 'v7_key': ch['config'], 'v7_tau': ch['tau'],
         'v7_training_areas': {'development': [it['aid'] for it in dev_items()], 'spent': f['areas']},
         'v7_development_scores': {q: ch[q] for q in ('C_hv', 'K_hv', 'F_hv', 'detected_km')},
         'v5_config': V5_CONFIG, 'v5_tau': 0.5,
         'secondary': {'v5@0.55': {'config': V5_CONFIG, 'tau': 0.55}, 'v6': {'config': V5_CONFIG, 'tau': 0.8},
                       'P_v4_nfa': 'P_v4 + NFA (log10 NFA < 0)'},
         'success': {'statistic': 'dK_hv = K_hv(v7) - K_hv(v5@0.5), pooled counts', 'delta': 0.03,
                     'guardrail': 'C_hv(v7) >= C_hv(v5@0.5) - 0.05 (point estimate)', 'guard': 0.05,
                     'bootstrap': 'paired area bootstrap, 10,000 replicates, seed 20261221, percentile 95%',
                     'verdicts': ['established worthwhile improvement: lower >= delta',
                                  'success: dK >= delta and lower > 0',
                                  'improvement below the margin: lower > 0 and dK < delta',
                                  'inconclusive: interval includes 0 and upper >= delta',
                                  'fell short: upper < delta']},
         'scene_fallback_min_clear': 0.98, 'min_valid_fraction': 0.98,
         'python_source_commit': commit(), 'source_sha256': sha(__file__)}
    save(a.out, P)
    print('frozen', a.out, {k: P[k] for k in ('v7_key', 'v7_tau', 'fresh_areas')})


def paired_bootstrap_ckf(a_rows, b_rows, n=10000, seed=20261221):
    """Resample areas; pooled C_hv, K_hv and F_hv of each method and their differences (a - b)."""
    rng = np.random.default_rng(seed)
    keys = ('hit_hv', 'n_hv', 'det_hv', 'n_det')
    A = np.array([[r[q] for q in keys] for r in a_rows], float)
    B = np.array([[r[q] for q in keys] for r in b_rows], float)

    def ckf(M):
        C = M[..., 0] / M[..., 1]
        K = np.divide(M[..., 2], M[..., 3], out=np.zeros_like(M[..., 2]), where=M[..., 3] > 0)
        F = np.divide(2 * C * K, C + K, out=np.zeros_like(C), where=(C + K) > 0)
        return {'C': C, 'K': K, 'F': F}
    idx = rng.integers(0, len(A), size=(n, len(A)))
    ra, rb = ckf(A[idx].sum(1)), ckf(B[idx].sum(1))
    pa, pb = ckf(A.sum(0)), ckf(B.sum(0))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    out = {'n_replicates': n, 'seed': seed, 'n_areas': len(A)}
    for m in 'CKF':
        out[f'd{m}_point'] = float(pa[m] - pb[m])
        out[f'd{m}_95'] = q(ra[m] - rb[m])
        out[f'{m}_a_95'], out[f'{m}_b_95'] = q(ra[m]), q(rb[m])
    return out


def verdict_k(boot, delta, guard):
    lo, hi = boot['dK_95']
    d = boot['dK_point']
    if lo >= delta:
        v = 'established worthwhile improvement'
    elif d >= delta and lo > 0:
        v = 'success'
    elif lo > 0:
        v = 'improvement below the margin'
    elif hi < 0:
        v = 'fell short (worse than v5)'
    elif hi < delta:
        v = 'fell short'
    else:
        v = 'inconclusive'
    g = boot['dC_point'] >= -guard
    return {'verdict': v, 'guardrail_C_met': bool(g),
            'established': bool(g and v in ('established worthwhile improvement', 'success')),
            'dK_point': d, 'dK_95': [lo, hi], 'dC_point': boot['dC_point'], 'dC_95': boot['dC_95'],
            'delta': delta, 'guard': guard}


def test(a):
    """v7 fresh test (tasks/power-hv-v7-test-rules.md), run once."""
    t0 = time.monotonic()
    P = load(a.protocol)
    cpath = V7_FRESH / 'cohort.json'
    for name, path, key in (('rules', TEST_RULES, 'rules_sha256'), ('floor', FLOOR, 'floor_sha256'),
                            ('cohort', cpath, 'fresh_cohort_sha256')):
        if sha(path) != P[key]:
            raise ValueError(f'{name} differs from the frozen protocol')
    a.out.mkdir(parents=True, exist_ok=False)
    spent, smaps = spent_items()
    dev_ids = [e['aoi_id'] for e in v4.cohort_dev(v5.DEV_COHORT)[1]]
    if [it['aid'] for it in spent] != P['v7_training_areas']['spent'] or dev_ids != P['v7_training_areas']['development']:
        raise ValueError('training areas differ from the protocol')
    c7, c5 = P['v7_config'], P['v5_config']
    tables = {}
    for W in sorted({c7['W'], c5['W']}):
        dn, dx, drows, seen = None, [], [], []
        for it in dev_items():
            names, x, rows, _ = area_table(it, maps_for(it['aid'], True), W)
            dn = dn or names
            dx.append(x)
            drows += rows
            seen.append(it['aid'])
        if seen != dev_ids:
            raise ValueError('development areas differ')
        S = {}
        for it in spent:
            names, x, rows, segs = area_table(it, smaps[it['aid']], W)
            if names != dn:
                raise ValueError('feature columns differ')
            S[it['aid']] = (x, rows, segs)
        tables[W] = (dn, np.vstack(dx), drows, S)
        print(now(), f'training tables W={W:g}', flush=True)
    with threadpool_limits(limits=4):
        dn, dx, drows, S = tables[c7['W']]
        x7 = np.vstack([dx] + [S[k][0] for k in P['v7_training_areas']['spent']])
        r7 = drows + [r for k in P['v7_training_areas']['spent'] for r in S[k][1]]
        clf7 = fit(x7, r7, c7['T'])
        dn5, dx5, drows5, S5 = tables[c5['W']]
        clf5 = fit(dx5, drows5, c5['T'])
    n_rows = {'v7': len(r7), 'v5': len(drows5)}
    # reproduction: the v5 fit must give the frozen v5 segments and the v6 test's v5 counts
    for aid in v5.TEST_IDS:
        x, rows, segs = S5[aid]
        mine = select(segs, rows, proba(clf5, x, 'y5'), 0.5)
        ff = load(v5.OUT / 'test_segments' / f'{aid}_epsg3301.geojson')['features']
        geoms = [f['geometry']['coordinates'] for f in ff if f['properties']['output'] == 'v5_stageB_power@p0.5']
        if len(geoms) != len(mine) or any(not np.allclose(g, s_['geom'].coords) for g, s_ in zip(geoms, mine)):
            raise ValueError(f'v5 reproduction failed for {aid}')
    tres = load(TEST / 'results.json')
    byid = {it['aid']: it for it in spent}
    for aid in tres['per_area']['v5']:
        x, rows, segs = S5[aid]
        c = counts(byid[aid], select(segs, rows, proba(clf5, x, 'y5'), 0.5))
        if any(c[k] != tres['per_area']['v5'][aid][k] for k in ('hit_hv', 'n_hv', 'det_hv', 'n_det')):
            raise ValueError(f'v5 counts differ from the v6 test for {aid}')
    print(now(), 'v5 reproduced on', len(v5.TEST_IDS), 'v5 test areas and', len(tres['per_area']['v5']),
          'v6 fresh areas', flush=True)
    del tables, S, S5, smaps, spent
    # fresh areas
    deviations, items = [], []
    for it in fresh_items(V7_FRESH):
        vf = float(it['valid'].mean())
        if vf < P['min_valid_fraction']:
            deviations.append({'kind': 'area dropped', 'aid': it['aid'], 'valid_fraction': vf,
                               'rule': 'tasks/power-hv-v7-test-rules.md section 2'})
            print('DROPPED', it['aid'], 'valid fraction', vf, flush=True)
            continue
        items.append(it)
    models = {'v7': (clf7, c7, P['v7_tau']), 'v5': (clf5, c5, P['v5_tau']),
              'v5@0.55': (clf5, c5, P['secondary']['v5@0.55']['tau']), 'v6': (clf5, c5, P['secondary']['v6']['tau'])}
    outputs = {k: [] for k in (*models, 'P_v4_nfa')}
    per = {k: [] for k in outputs}
    with threadpool_limits(limits=4):
        for it in items:
            aid = it['aid']
            maps = fresh_maps(aid, V7_FRESH)
            refs = v4.ref_samples(it)
            tabs, probs = {}, {}
            for name, (clf, c, tau) in models.items():
                key = (c['W'], c['T'], id(clf))
                if c['W'] not in tabs:
                    tabs[c['W']] = area_table(it, maps, c['W'])
                _, x, rows, segs = tabs[c['W']]
                if key not in probs:
                    probs[key] = proba(clf, x, c['T'])
                sel = select(segs, rows, probs[key], tau)
                outputs[name].append(sel)
                per[name].append(counts(it, sel, refs) | {'aid': aid, 'stratum': it['stratum']})
            pv4 = [s_ for s_ in v4.extract_lines(maps[1], it['valid'], it['transform'], keep_all=True)
                   if s_['nfa_log10'] < 0]
            outputs['P_v4_nfa'].append(pv4)
            per['P_v4_nfa'].append(counts(it, pv4, refs) | {'aid': aid, 'stratum': it['stratum']})
            print(now(), aid, {k: [round(metrics(strip([per[k][-1]]))[q] or 0, 3) for q in ('C_hv', 'K_hv')]
                               for k in per}, flush=True)
    res = {'protocol': P, 'protocol_sha256': sha(a.protocol), 'cohort_sha256': sha(cpath), 'deviations': deviations,
           'training_rows': n_rows, 'v5_reproduced': True,
           'pooled': {k: metrics(strip(v)) for k, v in per.items()},
           'per_area': {k: {r['aid']: metrics(strip([r])) | {'stratum': r['stratum']} for r in v}
                        for k, v in per.items()},
           'by_stratum': {k: {st: metrics(strip([r for r in v if r['stratum'] == st])) for st in ('>=220 kV', '110 kV')
                              if any(r['stratum'] == st for r in v)} for k, v in per.items()}}
    boots = {f'v7_minus_{b}': paired_bootstrap_ckf(strip(per['v7']), strip(per[b])) for b in per if b != 'v7'}
    res['paired_bootstrap'] = boots
    res['decision'] = verdict_k(boots['v7_minus_v5'], P['success']['delta'], P['success']['guard'])
    res['leave_one_out'] = {}
    for i, it in enumerate(items):
        keep = [j for j in range(len(items)) if j != i]
        m7 = metrics(strip([per['v7'][j] for j in keep]))
        m5 = metrics(strip([per['v5'][j] for j in keep]))
        res['leave_one_out'][it['aid']] = {f'd{q[0]}': m7[q] - m5[q] for q in ('C_hv', 'K_hv', 'F_hv')}
    gdir = a.out / 'segments'
    gdir.mkdir()
    for i, it in enumerate(items):
        feats = [{'type': 'Feature', 'geometry': mapping(s_['geom']), 'properties': {'output': k}}
                 for k in outputs for s_ in outputs[k][i]]
        save(gdir / f"{it['aid']}_epsg3301.geojson", {'type': 'FeatureCollection', 'features': feats})
    res.update(created_utc=now(), python=platform.python_version(), revision=commit(),
               source_sha256={'floor': sha(__file__), 'power_hv': sha(Path(__file__).parent / 'power_hv.py'),
                              'power_hv_test': sha(Path(__file__).parent / 'power_hv_test.py')},
               elapsed_s=round(time.monotonic() - t0, 1))
    save(a.out / 'results.json', res)
    print('pooled', {k: {q: round(v[q], 4) for q in ('C_hv', 'K_hv', 'F_hv', 'detected_km')}
                     for k, v in res['pooled'].items()})
    print('decision', res['decision'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('develop')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('test')
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    {'develop': develop, 'freeze': freeze, 'test': test}[a.cmd](a)


if __name__ == '__main__':
    main()
