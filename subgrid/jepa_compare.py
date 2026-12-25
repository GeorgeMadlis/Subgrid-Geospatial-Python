"""Route comparison: does adding dense JEPA features to P_v4 cover more high-voltage spans at a fixed budget?

Design: 04_Problems_and_Cases/JEPA_PV4_Route_Comparison_Design.md in the research vault. Record: tasks/JEPA-Compare.md.

Commands (run from the repository root, each into a new directory)
  freeze --out DIR                                bundle for the worker (all 29 areas' images, training labels
                                                  only) and protocol.json with every constant and input hash
  fit    --stage DIR --features DIR --out DIR     the 21 P_v4-recipe fits; inner-validation maps, sealed outer maps
  score  --stage DIR --fits DIR --out DIR --part inner_val
  score  --stage DIR --fits DIR --out DIR --part outer --unseal    once only; needs the inner score first
  amend  --stage DIR --fits DIR                   amendment 1 (primary budget 0.557, 0.305 as sensitivity);
                                                  refused once any partition has been scored

The worker (subgrid/jepa_compare_worker.py) makes the encoder features and the supervised control encoders.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString

from subgrid import jepa_compare_worker as cworker
from subgrid import jepa_wp1_worker as wp1
from subgrid import linear_v4 as v4
from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid import pv4_refit
from subgrid.corridor_data import TO_M, commit, load, now, save, sha, voltage_kv
from subgrid.jepa_wp0 import Union, areas, name_pairs, osm, power_index, ref_tokens
from subgrid.jepa_wp1 import WP0_LABELS_SHA256, WP0_MANIFEST_SHA256, component_ap, reflectance
from subgrid.linear_v4 import sample_raster
from subgrid.linear_v5 import extract_nms

ROOT = Path(__file__).resolve().parent.parent
WP0 = ROOT / 'runs' / 'jepa-wp0-20261225'
WP1_SEEDS = ROOT / 'runs' / 'jepa-wp1-seeds-20261225'
WP1_STAGE_PROTOCOL_SHA256 = '95f6a7ea'          # prefix, checked against the seed runs' recorded protocol hash
REFIT = ROOT / 'runs' / 'pv4-refit-20261225' / 'refit'
BUDGET = ROOT / 'runs' / 'budget-oof-20261225' / 'budget.json'

SEEDS = [17, 18, 19, 20, 21]
ARMS = {
    'A0': {'extra': None, 'seeded': False, 'role': 'operational baseline: refitted P_v4 maps, already frozen'},
    'A1': {'extra': 'dense', 'seeded': True, 'role': 'P_v4 + 128 dense JEPA features'},
    'C1': {'extra': 'pixel', 'seeded': True, 'role': 'P_v4 + 128 masked-pixel features (G4 control)'},
    'C2': {'extra': 'sup', 'seeded': True, 'role': 'P_v4 + 128 supervised-encoder features, cross-fitted (G4)'},
    'D1': {'extra': 'random', 'seeded': True, 'role': 'P_v4 + 128 random-encoder features (diagnostic)'},
    'D2': {'extra': 'contrast', 'seeded': False, 'role': 'P_v4 + 20 raw-band and fixed-contrast features (diag.)'},
}
SEARCH = {
    'extract': 'linear_v5.extract_nms, hysteresis low 0.4 / high 0.6, eps_log10 0.0, mask = las.load_item valid',
    'span_m': 278.85375291535155, 'gap_factor': 3,
    'rank': 'length x (1 - median MOSS max road probability sampled every 5 m)',
    'budget_km_per_km2': 0.30485102280199244,
    'budget_source': 'runs/budget-oof-20261225/budget.json: steps 1-3 on the grouped P_v4 training out-of-fold maps, '
                     'top ceil(n/10) paths per area',
    'historical_budget_km_per_km2': 0.5572380834475096,
    'rule': 'stop before the first path that would exceed the area budget; skip rule as sensitivity',
    'tolerance_m': 40.0, 'sensitivity_tolerance_m': 60.0,
}
CRITERIA = {
    'primary': 'pooled span coverage of WP0 eligible spans (both supports and midpoint within 40 m of one '
               'shortlisted path), primary budget, stop rule',
    'gain_over_A0': 'mean over seeds of (A1 - A0) covered spans > 0; > 0 after omitting any one system; '
                    'no increase in false joins per verified break (open until breaks exist); guardrail: mean A1 '
                    'off-power shortlisted km <= A0',
    'g4_coverage': 'for C1 and C2 separately: sum over the five paired seeds of (A1 - control) covered spans >= '
                   'ceil(0.25 x spans), i.e. a mean of >= 5 points (16 on 63 spans); and the sum > 0 after '
                   'omitting any one system',
    'g4_breaks': 'needs >= 10 independently verified breaks across >= 3 systems, frozen before outer predictions '
                 'are inspected; none exist, so G4 is reported as insufficient evidence',
    'decisions': 'none between inner validation and outer; outer is unsealed once unless a technical failure, '
                 'leakage or invalid input is documented',
}
DESIGN = ('Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_PV4_Route_Comparison_Design.md, '
          'approved 2026-12-25 with amendments; primary budget 0.305 chosen by the user')


# ---------- small pieces ----------

def cells_from_tokens(f, shape):
    """(h//2, w//2, d) token features -> (h, w, d) cell features; an untiled last row or column is NaN."""
    h, w = shape
    out = np.full((h, w, f.shape[-1]), np.nan, np.float32)
    out[:2 * f.shape[0], :2 * f.shape[1]] = np.repeat(np.repeat(f, 2, 0), 2, 1)
    return out


def contrast_cells(x, shape):
    """D2: the 20 WP1 raw-band and contrast channels per cell, from the standardised bundle image."""
    c = wp1.contrast_features(wp1.even(x)).transpose(1, 2, 0)
    h, w = shape
    out = np.full((h, w, c.shape[-1]), np.nan, np.float32)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def sample_points(items, idx, ykey='yP', max_neg=12000, seed=0):
    """The rows linear_v4.sample_xy draws (max_pos None), so every arm is fitted on the same cells."""
    rng = np.random.default_rng(seed)
    pts = []
    for i in idx:
        y = items[i][ykey]
        pos, neg = np.argwhere(y == 1), np.argwhere(y == 0)
        if len(neg) > max_neg:
            neg = neg[rng.choice(len(neg), max_neg, replace=False)]
        pts.append(np.vstack([pos, neg]))
    return pts


def net_needed(n_spans, seeds=5, points=0.05):
    return math.ceil(points * seeds * n_spans - 1e-9)


def span_points(spans):
    a = np.array([s['a'] for s in spans])
    b = np.array([s['b'] for s in spans])
    return shapely.points(np.stack([a, (a + b) / 2, b], axis=1))       # (n, 3)


def covered(lines, pts, tol):
    """One flag per span: both supports and the midpoint within tol of the same line."""
    if not len(lines) or not len(pts):
        return np.zeros(len(pts), bool)
    d = shapely.distance(np.asarray(lines, dtype=object)[:, None, None], pts[None])
    return (d <= tol).all(axis=2).any(axis=0)


def rank_paths(it, lines):
    rows = []
    for ln in lines:
        xy, _ = las.profile_points(ln)
        prob = sample_raster(it['maps']['MOSS_max'], xy, it['transform'])
        median = float(np.nanmedian(prob)) if np.isfinite(prob).any() else 1.0
        rows.append({'length': ln.length, 'road_median': median, 'moss': ln.length * (1 - median)})
    return sorted(range(len(rows)), key=lambda k: -rows[k]['moss']), rows


def shortlist(order, rows, budget_m, skip=False):
    used, chosen = 0.0, np.zeros(len(rows), bool)
    for i in order:
        if used + rows[i]['length'] > budget_m:
            if skip:
                continue
            break
        used += rows[i]['length']
        chosen[i] = True
    return chosen


def osm_lines(a):
    """All OSM power ways (line, minor_line, cable) and the >= 110 kV lines, in EPSG:3301 metres."""
    nodes, ways, _, _, _ = power_index(osm(a))
    every, hv = [], []
    for w in ways.values():
        pts = [TO_M(nodes[n]['lon'], nodes[n]['lat']) for n in w.get('nodes', []) if n in nodes]
        if len(pts) < 2:
            continue
        ln = LineString(pts)
        every.append(ln)
        kv = voltage_kv(w.get('tags', {}))
        if w.get('tags', {}).get('power') == 'line' and kv is not None and kv >= 110:
            hv.append(ln)
    return shapely.union_all(every) if every else None, shapely.union_all(hv) if hv else None


def bridges(line, pieces):
    """Parts of a linked path not on its own ridge pieces and longer than the junction allowance."""
    if not pieces:
        return []
    rest = line.difference(shapely.union_all([p.buffer(1.0) for p in pieces]))
    parts = list(getattr(rest, 'geoms', [rest])) if not rest.is_empty else []
    return [p for p in parts if p.length > lc.JUNCTION_M]


def systems(part_areas, per_area):
    """Line system of each way with eligible spans, by the WP0 rule (shared supports, refs or endpoint names)."""
    keys = sorted({s['way'] for aid in part_areas for s in per_area[aid]['spans']})
    u, owner = Union(set(keys)), {}
    by_id = {a['aoi_id']: a for a in areas()}
    for aid in part_areas:
        nodes, ways, _, _, _ = power_index(osm(by_id[aid]))
        for wid in sorted(set(keys) & set(ways)):
            w = ways[wid]
            toks = [('s', n) for n in w.get('nodes', []) if nodes.get(n, {}).get('tags', {}).get('power')
                    in ('tower', 'pole')]
            toks += [('r', t) for t in ref_tokens(w.get('tags', {}))]
            toks += [('n', p) for p in name_pairs(w.get('tags', {}))]
            for tok in toks:
                if tok in owner:
                    u.join(owner[tok], wid)
                else:
                    owner[tok] = wid
    roots = sorted({u.find(k) for k in keys})
    return {k: f'S{roots.index(u.find(k))}' for k in keys}


# ---------- freeze ----------

def freeze(out):
    if sha(WP0 / 'split_manifest.json') != WP0_MANIFEST_SHA256 or sha(WP0 / 'weak_labels.npz') != WP0_LABELS_SHA256:
        raise SystemExit('WP0 outputs differ from the frozen manifest')
    m = load(WP0 / 'split_manifest.json')
    part = m['partition_of_area']
    wp1p = load(WP1_SEEDS / 'stage' / 'protocol.json')
    enc_sha = {}
    for s in SEEDS:
        run = WP1_SEEDS / 'incoming' / f'seed_{s}'
        res = load(run / 'result.json')
        if not res['protocol_sha256'].startswith(WP1_STAGE_PROTOCOL_SHA256) or res['seed'] != s:
            raise SystemExit(f'WP1 seed run {s} does not belong to the frozen rerun')
        for arm in ('dense', 'pixel'):
            if res['arms'][arm]['status'] != 'complete':
                raise SystemExit(f'WP1 seed {s} {arm} incomplete')
            enc_sha[f'seed_{s}/encoder_{arm}.pt'] = sha(run / f'encoder_{arm}.pt')
    refit = load(REFIT / 'refit.json')
    for f, h in refit['files_sha256'].items():
        if sha(REFIT / f) != h:
            raise SystemExit(f'P_v4 refit file changed: {f}')
    budget = load(BUDGET)
    if abs(budget['rate_km_per_km2'] - SEARCH['budget_km_per_km2']) > 1e-12:
        raise SystemExit('Budget file differs from the frozen constant')
    if budget['oof_sha256'] != refit['files_sha256']['P_v4_train_oof.npz']:
        raise SystemExit('Budget was not computed on the refitted training out-of-fold maps')

    by_id = {a['aoi_id']: a for a in areas()}
    train = sorted(a for a, p in part.items() if p == 'train')
    inner = sorted(a for a, p in part.items() if p == 'inner_val')
    outer = sorted(a for a, p in part.items() if p == 'outer')
    for aid in train + inner + outer:
        d = Path(by_id[aid]['dir'])
        for n, h in m['areas'][aid]['inputs_sha256'].items():
            if sha(d / n) != h:
                raise SystemExit(f'Input changed since WP0: {aid}/{n}')
    mean = np.array(wp1p['normalisation']['mean'])
    std = np.array(wp1p['normalisation']['std'])
    labels = np.load(WP0 / 'weak_labels.npz')
    old = np.load(WP1_SEEDS / 'stage' / 'data.npz')
    bundle = {}
    for aid in train + inner + outer:
        r, valid, _ = reflectance(by_id[aid])
        z = (r - mean[:, None, None]) / std[:, None, None]
        bundle[f'x_{aid}'] = np.nan_to_num(z, nan=0.0).astype(np.float32)
        bundle[f'v_{aid}'] = valid
        if aid in train + inner and not (np.array_equal(old[f'x_{aid}'], bundle[f'x_{aid}'])
                                         and np.array_equal(old[f'v_{aid}'], valid)):
            raise SystemExit(f'Bundle image differs from the WP1 bundle: {aid}')
    for aid in train:
        bundle[f'y_{aid}'] = labels[aid]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'data.npz', **bundle)
    for f in (cworker.__file__, wp1.__file__):
        (out / Path(f).name).write_bytes(Path(f).read_bytes())

    per_area = m['areas']
    sys_inner, sys_outer = systems(inner, per_area), systems(outer, per_area)
    for name, s, members in (('inner_val', sys_inner, inner), ('outer', sys_outer, outer)):
        if len(set(s.values())) != m['partitions'][name]['hv_line_systems']:
            raise SystemExit(f'System count differs from WP0 for {name}')
    comps = {p: [[c['component'], [a for a in c['areas'] if a in part]] for c in m['components']
                 if c.get('partition') == p] for p in ('inner_val', 'outer')}
    protocol = {
        'created_utc': now(), 'source_commit': commit(), 'design': DESIGN,
        'local_sha256': sha(__file__), 'pv4_refit_sha256': sha(pv4_refit.__file__),
        'worker': {'compare_sha256': sha(cworker.__file__), 'wp1_sha256': sha(wp1.__file__)},
        'data_sha256': sha(out / 'data.npz'),
        'wp0': {'manifest_sha256': WP0_MANIFEST_SHA256, 'labels_sha256': WP0_LABELS_SHA256},
        'wp1_stage_protocol_sha256': sha(WP1_SEEDS / 'stage' / 'protocol.json'),
        'wp1_cfg': json.loads(json.dumps(wp1.CFG)), 'sup': json.loads(json.dumps(cworker.SUP)),
        'encoders_sha256': enc_sha, 'seeds': SEEDS,
        'bundle': {'areas': train + inner + outer, 'train': train, 'inner': inner, 'outer': outer,
                   'inner_components': wp1p['bundle']['inner_components']},
        'normalisation': 'WP1 training-partition mean and std, applied unchanged to every area',
        'c2_folds': refit['train_oof_fold'],
        'pv4': {'recipe': pv4_refit.RULES['recipe'], 'refit_files_sha256': refit['files_sha256'],
                'train_samples': refit['train_samples']},
        'arms': ARMS, 'search': SEARCH, 'criteria': CRITERIA, 'budget_sha256': sha(BUDGET),
        'systems': {'inner_val': sys_inner, 'outer': sys_outer}, 'components': comps,
        'features': 'token features copied to their 4 cells; an untiled last row or column is NaN',
    }
    save(out / 'protocol.json', protocol)
    print('areas', len(train), len(inner), len(outer), 'data', protocol['data_sha256'][:12],
          'systems', len(set(sys_inner.values())), len(set(sys_outer.values())))


# ---------- fit ----------

AMENDMENT_1 = {
    'decided': '2026-12-26, by the user, after the fits and before any inner-validation or outer score',
    'reason': 'training-only check (runs/budget-oof-20261225/train_oof_shortlist_check.txt): at 0.305 the '
              'shortlist keeps 8 of the 21 training spans any candidate reaches, at 0.557 it keeps 19',
    'search': {'budget_km_per_km2': 0.5572380834475096,
               'budget_source': 'WP0 historical operational budget (archived v5 LAS paths, old folds)',
               'sensitivity_budget_km_per_km2': 0.30485102280199244,
               'sensitivity_budget_source': 'runs/budget-oof-20261225/budget.json (grouped P_v4 training OOF maps)'},
    'unchanged': 'arms, encoders, features, fits, search steps 1-3, tolerances, outcomes and criteria',
}


def check_stage(stage):
    """The frozen protocol, with the recorded amendment applied. Source must match the freeze or the amendment."""
    protocol = load(stage / 'protocol.json')
    amend = stage / 'amendment_1.json'
    if amend.exists():
        a = load(amend)
        if a['protocol_sha256'] != sha(stage / 'protocol.json') or a['local_sha256'] != sha(__file__):
            raise SystemExit('Source or protocol differs from the recorded amendment')
        protocol['search'] = {**protocol['search'], **a['amendment']['search']}
        protocol['amendments'] = [a]
    elif protocol['local_sha256'] != sha(__file__):
        raise SystemExit('Local source differs from the frozen protocol')
    return protocol


def amend(stage, fits):
    protocol = load(stage / 'protocol.json')
    if (stage / 'amendment_1.json').exists():
        raise SystemExit('Amendment 1 already recorded')
    if (fits / 'inner_val_scored').exists() or (fits / 'OUTER_UNSEALED').exists():
        raise SystemExit('A partition has been scored; the protocol can no longer be amended')
    save(stage / 'amendment_1.json', {
        'created_utc': now(), 'protocol_sha256': sha(stage / 'protocol.json'),
        'previous_local_sha256': protocol['local_sha256'], 'local_sha256': sha(__file__),
        'fits_sha256': sha(fits / 'fits.json'), 'amendment': AMENDMENT_1})
    print('amendment 1 recorded:', AMENDMENT_1['search'])


def fit(stage, features, out):
    protocol = check_stage(stage)
    res = load(features / 'result.json')
    if res['protocol_sha256'] != sha(stage / 'protocol.json') or res['smoke']:
        raise SystemExit('Features were not made under this protocol')
    for f, h in res['files_sha256'].items():
        if sha(features / f) != h:
            raise SystemExit(f'Feature file changed: {f}')
    b = protocol['bundle']
    its = pv4_refit.items()
    pos = {it['aid']: i for i, it in enumerate(its)}
    base = pv4_refit.cols(its)
    idx = [pos[a] for a in b['train']]
    pts = sample_points(its, idx)
    y = np.concatenate([its[i]['yP'][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])
    Xb = np.vstack([its[i]['X'][p[:, 0], p[:, 1]][:, base] for i, p in zip(idx, pts)])
    if len(y) != protocol['pv4']['train_samples']:
        raise SystemExit('Training sample count differs from the P_v4 refit')
    data = np.load(stage / 'data.npz')
    out.mkdir(parents=True, exist_ok=False)
    record = {'created_utc': now(), 'protocol_sha256': sha(stage / 'protocol.json'),
              'features_result_sha256': sha(features / 'result.json'), 'fits': {}, 'files_sha256': {}}

    def extra_for(arm, seed):
        kind = ARMS[arm]['extra']
        if kind == 'contrast':
            return {a: contrast_cells(data[f'x_{a}'], its[pos[a]]['shape']) for a in b['areas']}
        f = np.load(features / f'features_{kind}_s{seed}.npz')
        out = {}
        for a in b['areas']:
            h, w = its[pos[a]]['shape']
            if f[a].shape[:2] != (h // 2, w // 2):
                raise SystemExit(f'Feature grid does not match the P_v4 grid: {a}')
            out[a] = cells_from_tokens(f[a], (h, w))
        return out

    jobs = [(a, s) for a in ('A1', 'C1', 'C2', 'D1') for s in protocol['seeds']] + [('D2', None)]
    for arm, seed in jobs:
        name = arm if seed is None else f'{arm}_s{seed}'
        ex = extra_for(arm, seed)
        X = np.hstack([Xb, np.vstack([ex[its[i]['aid']][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])])
        clf = v4.hgb().fit(X, y)
        maps = {}
        for a in b['inner'] + b['outer']:
            it = its[pos[a]]
            h, w = it['shape']
            Xa = np.concatenate([it['X'][..., base], ex[a]], axis=-1).reshape(h * w, -1)
            p = clf.predict_proba(Xa)[:, 1].reshape(h, w).astype('float32')
            p[~it['valid']] = np.nan
            maps[a] = p
        np.savez_compressed(out / f'{name}_inner_val.npz', **{a: maps[a] for a in b['inner']})
        np.savez_compressed(out / f'{name}_outer_SEALED.npz', **{a: maps[a] for a in b['outer']})
        for f in (f'{name}_inner_val.npz', f'{name}_outer_SEALED.npz'):
            record['files_sha256'][f] = sha(out / f)
        record['fits'][name] = {'samples': int(len(y)), 'columns': int(X.shape[1]), 'n_iter': int(clf.n_iter_)}
        print(name, record['fits'][name], flush=True)
        save(out / 'fits.json', record)
        del ex, X, clf


# ---------- score ----------

def score_map(it, p, spans, power, hv, km2, search):
    t = it['transform']
    segs = extract_nms(p, it['valid'], t, eps_log10=0.0)
    pieces = [s['geom'] for s in segs]
    linked = list(lc.paths(pieces, search['gap_factor'] * search['span_m']))
    lines = [ln for ln, _ in linked]
    observed = [MultiLineString([pieces[i] for i in meta['fragments']]) for _, meta in linked]
    order, rows = rank_paths(it, lines)
    pts = span_points(spans)
    out = {'paths': len(lines), 'candidate_km': sum(r['length'] for r in rows) / 1000}
    tol, tol2 = search['tolerance_m'], search['sensitivity_tolerance_m']
    out['all'] = covered(lines, pts, tol).tolist()
    alt = search.get('sensitivity_budget_km_per_km2', search['historical_budget_km_per_km2'])
    for label, rate in (('primary', search['budget_km_per_km2']), ('sensitivity', alt)):
        budget_m = rate * km2 * 1000
        for rule, skip in (('stop', False), ('skip', True)):
            ch = shortlist(order, rows, budget_m, skip)
            sel = [lines[i] for i in np.flatnonzero(ch)]
            key = f'{label}_{rule}'
            out[key] = covered(sel, pts, tol).tolist()
            out[f'{key}_km'] = float(sum(ln.length for ln in sel) / 1000)
            out[f'{key}_allowed_km'] = budget_m / 1000
            if key == 'primary_stop':
                out['primary_stop_60m'] = covered(sel, pts, tol2).tolist()
                out['primary_stop_unbridged'] = covered([observed[i] for i in np.flatnonzero(ch)], pts, tol).tolist()
                out['empty_shortlist'] = not sel
                near = power.buffer(tol) if power is not None else None
                out['off_power_km'] = float(sum((ln.difference(near) if near is not None else ln).length
                                                for ln in sel) / 1000)
                fj = 0
                for i in np.flatnonzero(ch):
                    for br in bridges(lines[i], [pieces[j] for j in linked[i][1]['fragments']]):
                        e0, e1 = shapely.Point(br.coords[0]), shapely.Point(br.coords[-1])
                        for x, z in ((e0, e1), (e1, e0)):
                            if (hv is not None and x.distance(hv) <= tol
                                    and (power is None or z.distance(power) > tol)):
                                fj += 1
                                break
                out['false_join_proxy'] = fj
    return out


def summarise(scores, spans_meta, part):
    """Pooled coverage per arm and seed, strata, systems, and the criteria."""
    n = len(spans_meta)
    names = sorted(scores)

    def count(name, key='primary_stop', keep=None):
        flags = np.concatenate([np.array(scores[name][a][key], bool) for a in sorted(scores[name])])
        if keep is not None:
            flags = flags[keep]
        return int(flags.sum())

    systems_ = np.array([s['system'] for s in spans_meta])
    strata = np.array([s['stratum'] for s in spans_meta])
    keys = ['primary_stop', 'primary_skip', 'sensitivity_stop', 'sensitivity_skip', 'all', 'primary_stop_60m',
            'primary_stop_unbridged']
    table = {}
    for name in names:
        row = {k: count(name, k) for k in keys}
        row.update({f'primary_stop_{s}': count(name, keep=strata == s) for s in ('long', 'short')})
        row.update({f'system_{s}': count(name, keep=systems_ == s) for s in sorted(set(systems_))})
        for k in ('primary_stop_km', 'primary_stop_allowed_km', 'off_power_km', 'false_join_proxy',
                  'candidate_km', 'paths'):
            row[k] = float(sum(scores[name][a][k] for a in scores[name]))
        row['empty_shortlists'] = int(sum(scores[name][a]['empty_shortlist'] for a in scores[name]))
        table[name] = row

    def arm_rows(arm):
        return [f'{arm}_s{s}' for s in SEEDS] if ARMS[arm]['seeded'] else [arm]

    def paired(arm, ctrl, keep=None):
        out = []
        for s in SEEDS:
            a = f'{arm}_s{s}'
            c = f'{ctrl}_s{s}' if ARMS[ctrl]['seeded'] else ctrl
            out.append(count(a, keep=keep) - count(c, keep=keep))
        return out

    sys_list = sorted(set(systems_))
    crit = {'spans': n, 'systems': sys_list, 'net_needed_g4': net_needed(n)}
    for ctrl in ('A0', 'C1', 'C2', 'D1', 'D2'):
        d = paired('A1', ctrl)
        loso = {s: sum(paired('A1', ctrl, keep=systems_ != s)) for s in sys_list}
        crit[f'A1_minus_{ctrl}'] = {'by_seed': d, 'sum': sum(d), 'mean_spans': float(np.mean(d)),
                                    'mean_points': 100 * float(np.mean(d)) / n, 'loso_sum': loso,
                                    'loso_all_positive': all(v > 0 for v in loso.values())}
    a0_off = table['A0']['off_power_km']
    a1_off = float(np.mean([table[r]['off_power_km'] for r in arm_rows('A1')]))
    crit['gain_over_A0'] = {'coverage_positive': crit['A1_minus_A0']['mean_spans'] > 0,
                            'loso_positive': crit['A1_minus_A0']['loso_all_positive'],
                            'off_power_km_A1_mean': a1_off, 'off_power_km_A0': a0_off,
                            'off_power_guardrail': a1_off <= a0_off,
                            'false_joins': 'open: no verified breaks'}
    crit['gain_over_A0']['coverage_part_met'] = (crit['gain_over_A0']['coverage_positive']
                                                 and crit['gain_over_A0']['loso_positive']
                                                 and crit['gain_over_A0']['off_power_guardrail'])
    g4 = {c: crit[f'A1_minus_{c}']['sum'] >= crit['net_needed_g4'] and crit[f'A1_minus_{c}']['loso_all_positive']
          for c in ('C1', 'C2')}
    crit['g4'] = {'coverage_part': g4, 'coverage_part_met': all(g4.values()),
                  'break_part': 'insufficient evidence: no verified breaks', 'decision':
                  'insufficient evidence' if all(g4.values()) else 'criterion not met (coverage part)'}
    means = {}
    for arm in ARMS:
        vals = [table[r]['primary_stop'] for r in arm_rows(arm)]
        means[arm] = {'mean_spans': float(np.mean(vals)), 'sd_spans': float(np.std(vals, ddof=1)) if len(vals) > 1
                      else None, 'mean_coverage': float(np.mean(vals)) / n}
    return {'partition': part, 'table': table, 'arm_means': means, 'criteria': crit}


def score(stage, fits, out, part, unseal=False):
    protocol = check_stage(stage)
    rec = load(fits / 'fits.json')
    if rec['protocol_sha256'] != sha(stage / 'protocol.json'):
        raise SystemExit('Fits were not made under this protocol')
    for f, h in rec['files_sha256'].items():
        if sha(fits / f) != h:
            raise SystemExit(f'Map file changed: {f}')
    if part == 'outer':
        if not unseal:
            raise SystemExit('The outer maps are sealed; pass --unseal to open them once')
        marker = fits / 'OUTER_UNSEALED'
        if marker.exists():
            raise SystemExit(f'The outer maps were already unsealed: {marker.read_text()}')
        if not (fits / 'inner_val_scored').exists():
            raise SystemExit('Score inner validation first')
    b = protocol['bundle']
    members = b['inner'] if part == 'inner_val' else b['outer']
    suffix = 'inner_val' if part == 'inner_val' else 'outer_SEALED'
    files = {'A0': REFIT / f'P_v4_{suffix}.npz'}
    if sha(files['A0']) != protocol['pv4']['refit_files_sha256'][f'P_v4_{suffix}.npz']:
        raise SystemExit('A0 maps changed')
    for arm in ARMS:
        if arm != 'A0':
            for s in (SEEDS if ARMS[arm]['seeded'] else [None]):
                name = arm if s is None else f'{arm}_s{s}'
                files[name] = fits / f'{name}_{suffix}.npz'
    out.mkdir(parents=True, exist_ok=False)
    if part == 'outer':
        (fits / 'OUTER_UNSEALED').write_text(now())
    m = load(WP0 / 'split_manifest.json')
    aois = {a['aoi_id']: a for a in load(las.OUT / 'aois.json')['aois']}
    by_id = {a['aoi_id']: a for a in areas()}
    sysmap = protocol['systems'][part]
    spans_meta, scores = [], {name: {} for name in files}
    loaded = {name: np.load(f) for name, f in files.items()}
    for aid in members:
        it = las.load_item(aois[aid])
        km2 = float(it['valid'].sum()) * abs(it['transform'][0] * it['transform'][4]) / 1e6
        spans = m['areas'][aid]['spans']
        spans_meta += [{'area': aid, 'way': s['way'], 'stratum': s['stratum'], 'system': sysmap[str(s['way'])]} for s in spans]
        power, hv = osm_lines(by_id[aid])
        for name in files:
            scores[name][aid] = score_map(it, loaded[name][aid], spans, power, hv, km2, protocol['search'])
        print(aid, len(spans), 'spans', {k: sum(v[aid]['primary_stop']) for k, v in scores.items()
                                         if k in ('A0', 'A1_s17', 'C1_s17', 'C2_s17')}, flush=True)
        del it
    labels = np.load(WP0 / 'weak_labels.npz')
    comps = [(k, [a for a in members_ if a in members]) for k, members_ in protocol['components'][part]]
    ap = {name: component_ap({a: np.nan_to_num(wp1.even(loaded[name][a])) for a in members}, labels, comps)
          for name in files}
    summary = summarise(scores, spans_meta, part)
    summary['cell_ap_mean'] = {name: v[1] for name, v in ap.items()}
    summary['cell_ap_by_component'] = {name: v[0] for name, v in ap.items()}
    result = {'created_utc': now(), 'protocol_sha256': sha(stage / 'protocol.json'),
              'fits_sha256': sha(fits / 'fits.json'), 'spans': spans_meta, 'per_map': scores, **summary}
    save(out / f'score_{part}.json', result)
    if part == 'inner_val':
        (fits / 'inner_val_scored').write_text(now())
    print(json.dumps({'arm_means': summary['arm_means'], 'criteria': summary['criteria']}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('freeze').add_argument('--out', type=Path, required=True)
    f = sub.add_parser('fit')
    for k in ('stage', 'features', 'out'):
        f.add_argument(f'--{k}', type=Path, required=True)
    s = sub.add_parser('score')
    for k in ('stage', 'fits', 'out'):
        s.add_argument(f'--{k}', type=Path, required=True)
    s.add_argument('--part', choices=['inner_val', 'outer'], required=True)
    s.add_argument('--unseal', action='store_true')
    m = sub.add_parser('amend')
    for k in ('stage', 'fits'):
        m.add_argument(f'--{k}', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'freeze':
        freeze(args.out)
    elif args.cmd == 'amend':
        amend(args.stage, args.fits)
    elif args.cmd == 'fit':
        fit(args.stage, args.features, args.out)
    else:
        score(args.stage, args.fits, args.out, args.part, args.unseal)


if __name__ == '__main__':
    main()
