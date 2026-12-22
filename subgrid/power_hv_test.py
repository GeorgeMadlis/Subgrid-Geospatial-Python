"""Run the frozen power v6 protocol and the frozen v5 comparator on the fresh areas, once."""
from __future__ import annotations

import platform
import time

import numpy as np
from shapely.geometry import mapping
from threadpoolctl import threadpool_limits

from subgrid import linear_v4 as v4, linear_v5 as v5, power_hv_data as fd
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.power_hv import (area_table, counts, fit, metrics, paired_bootstrap, proba, select)
from subgrid.power_metrics import dev_items, maps_for


def fresh_items(root=None):
    """Items for a fresh-area folder (default: the data module's current set)."""
    root = root or fd.OUT
    items = []
    for e in load(root / 'cohort.json')['aois']:
        aid = e['aoi_id']
        z = np.load(root / 'cache' / f'{aid}.npz')
        lab = np.load(root / 'labels' / f'{aid}.npz')
        valid = z['valid']
        yL = lab['y'].copy()
        yL[~valid] = -1
        items.append({'aid': aid, 'fold': -1, 'transform': z['transform'], 'shape': valid.shape, 'valid': valid,
                      'yP': z['yP'], 'yL': yL, 'clsL': lab['cls'],
                      'd': {c: lab[f'd{c}'].astype('float32') for c in v4.ALL_CLASSES},
                      'layers': {k[2:]: z[k] for k in z.files if k.startswith('L_')},
                      'ref': load(root / 'labels' / f'{aid}_reference_epsg3301.geojson')['features'],
                      'bounds': tuple(e['bounds']), 'stratum': e['stratum']})
    return items


def fresh_maps(aid, root=None):
    pred = (root or fd.OUT) / 'pred'
    with np.load(pred / 'HGB_P_v4.npz') as z:
        pv4 = z[aid]
    seeds = lambda h: np.mean([np.load(pred / 'unet' / f'UNET_{h}_s{s}.npz')[aid] for s in range(3)], axis=0)
    return seeds('L'), pv4, seeds('P')


def training(config, width_tables):
    """Rows and features for the frozen configuration's final fit."""
    W = config['W']
    x, rows = [width_tables[W]['dev'][0]], list(width_tables[W]['dev'][1])
    if config['D'] == 'dev29+large':
        for aid, (xa, ra, _) in width_tables[W]['large'].items():
            x.append(xa)
            rows += ra
    return np.vstack(x), rows


def verdict(boot, m_new, m_old, delta, guard):
    lo, hi = boot['dF_95']
    d = boot['dF_point']
    gC = m_new['C_hv'] >= m_old['C_hv'] - guard
    gK = m_new['K_hv'] >= m_old['K_hv'] - guard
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
    return {'verdict': v, 'guardrails_met': bool(gC and gK), 'guard_C': bool(gC), 'guard_K': bool(gK),
            'dF_point': d, 'dF_95': [lo, hi], 'delta': delta}


def test(a):
    t0 = time.monotonic()
    P = load(a.protocol)
    a.out.mkdir(parents=True, exist_ok=False)
    deviations = []
    if sha(fd.COHORT) != P['fresh_cohort_sha256']:
        # Only a replacement recorded under rules section 5, against the frozen cohort, is accepted.
        orig = fd.OUT / 'cohort_original.json'
        reps = load(fd.COHORT).get('replacements', [])
        if not (reps and orig.exists() and sha(orig) == P['fresh_cohort_sha256']
                and all(r['original_cohort_sha256'] == P['fresh_cohort_sha256'] for r in reps)):
            raise ValueError('Fresh cohort differs from the frozen protocol')
        deviations = [{'kind': 'area replacement', **r} for r in reps]
    cfg, v5cfg = P['v6_config'], P['v5_config']
    widths = sorted({cfg['W'], v5cfg['W']})
    large = v5.load_test_items()
    tables = {}
    for W in widths:
        dx, drows = [], []
        for it in dev_items():
            _, x, rows, _ = area_table(it, maps_for(it['aid'], True), W)
            dx.append(x)
            drows += rows
        L = {}
        for it in large:
            _, x, rows, segs = area_table(it, maps_for(it['aid'], False), W)
            L[it['aid']] = (x, rows, segs)
        tables[W] = {'dev': (np.vstack(dx), drows), 'large': L}
        print(now(), 'training tables W', W, flush=True)
    items = fresh_items()
    with threadpool_limits(limits=4):
        models = {}
        for name, c, tau in (('v6', cfg, P['v6_tau']), ('v5', v5cfg, P['v5_tau'])):
            x, rows = training(c, tables)
            models[name] = (fit(x, rows, c['T']), c, tau)
        outputs = {'v6': [], 'v5': [], 'P_v4_nfa': []}
        per = {k: [] for k in outputs}
        for it in items:
            aid = it['aid']
            maps = fresh_maps(aid)
            refs = v4.ref_samples(it)
            for name, (clf, c, tau) in models.items():
                _, x, rows, segs = area_table(it, maps, c['W'])
                sel = select(segs, rows, proba(clf, x, c['T']), tau)
                outputs[name].append(sel)
                per[name].append(counts(it, sel, refs) | {'aid': aid, 'stratum': it['stratum']})
            pv4 = [s for s in v4.extract_lines(maps[1], it['valid'], it['transform'], keep_all=True) if s['nfa_log10'] < 0]
            outputs['P_v4_nfa'].append(pv4)
            per['P_v4_nfa'].append(counts(it, pv4, refs) | {'aid': aid, 'stratum': it['stratum']})
            print(now(), aid, {k: (round(metrics([{q: w for q, w in per[k][-1].items() if q not in ('aid', 'stratum')}])['F_hv'], 3))
                               for k in per}, flush=True)
    strip = lambda rows: [{q: w for q, w in r.items() if q not in ('aid', 'stratum')} for r in rows]
    res = {'protocol': P, 'cohort_sha256': sha(fd.COHORT), 'deviations': deviations, 'pooled': {k: metrics(strip(v)) for k, v in per.items()},
           'per_area': {k: {r['aid']: metrics(strip([r])) | {'stratum': r['stratum']} for r in v} for k, v in per.items()},
           'by_stratum': {k: {s: metrics(strip([r for r in v if r['stratum'] == s])) for s in ('>=220 kV', '110 kV')}
                          for k, v in per.items()}}
    boot = paired_bootstrap(strip(per['v6']), strip(per['v5']))
    res['paired_bootstrap_v6_minus_v5'] = boot
    res['paired_bootstrap_v6_minus_P_v4'] = paired_bootstrap(strip(per['v6']), strip(per['P_v4_nfa']))
    res['decision'] = verdict(boot, res['pooled']['v6'], res['pooled']['v5'], P['success']['delta'],
                              P['success']['guardrail'])
    # leave-one-area-out deltas (descriptive)
    res['leave_one_out_dF'] = {}
    for i, it in enumerate(items):
        keep = [j for j in range(len(items)) if j != i]
        res['leave_one_out_dF'][it['aid']] = (metrics(strip([per['v6'][j] for j in keep]))['F_hv']
                                              - metrics(strip([per['v5'][j] for j in keep]))['F_hv'])
    gdir = a.out / 'segments'
    gdir.mkdir()
    for i, it in enumerate(items):
        feats = [{'type': 'Feature', 'geometry': mapping(s['geom']), 'properties': {'output': k}}
                 for k in outputs for s in outputs[k][i]]
        save(gdir / f"{it['aid']}_epsg3301.geojson", {'type': 'FeatureCollection', 'features': feats})
    res.update(created_utc=now(), python=platform.python_version(), revision=commit(),
               source_sha256={'test': sha(__file__), 'power_hv': sha(fd.Path(__file__).parent / 'power_hv.py')},
               protocol_sha256=sha(a.protocol), elapsed_s=round(time.monotonic() - t0, 1))
    save(a.out / 'results.json', res)
    print('pooled', {k: {q: round(v[q], 4) for q in ('C_hv', 'K_hv', 'F_hv', 'F_power')} for k, v in res['pooled'].items()})
    print('decision', res['decision'])
