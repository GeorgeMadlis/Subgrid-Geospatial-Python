"""Test significance on linked chains rather than single pieces. See tasks/Chain-Significance.md (revision 1).

Commands (run from the repository root, each into a new directory)
  reproduce --out DIR                 Stage 0. Arm B on A0 seeds 0-4, training and inner, must equal
                                      jepa_compare.score_map and the released Stage 2 flags. Arm C is never run on a
                                      real map by this command.
  freeze --reproduce DIR --out DIR    refuses uncommitted code or protocol and a failed reproduction; hashes the
                                      code, the protocol, the reproduction record and every input
  screen --freeze DIR --out DIR       Stage 1, once: B and C on every map. Saves raw per-span flags and path tables
                                      before any summary, then the gate (D3)

Arm B is the frozen search. Arm C links every piece that survives the length and width checks with the unchanged
linker, then applies linear_v4.nfa_log10 to each whole path, bridges included, with the frozen tau values, q_tau and
number of tests. A path is kept if its log10 NFA < eps (0; -2 and -4 as sensitivities). Ranking, budget and scoring
are unchanged. Only the 16 training and 8 inner areas are read; no outer map is opened.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiLineString

from subgrid import jepa_compare as jc
from subgrid import jepa_stage0 as s0
from subgrid import linear_v4 as v4
from subgrid import linear_v5 as v5
from subgrid import moss_las_eval as las
from subgrid import ridge_response as rr
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.jepa_wp1 import WP0_MANIFEST_SHA256

ROOT = jc.ROOT
PROTOCOL = 'tasks/Chain-Significance.md'
APPROVED_PROTOCOL_SHA256 = '8b731bb0b517bdc547a164c1a917d9a3f7a8fa258cdfefaf76fd2760feee1086'
STAGE2 = 'runs/temporal-stage2-20261226'
PINNED = {
    f'{STAGE2}/stage/protocol.json': 'e71c470fe1af75cd16206e1bd3829b55f5a1ef29deb540201ff50a77c27e1289',
    f'{STAGE2}/fits/fits.json': '311cc93bf71d407ed7ac5a0891b4679988e0a4a821686ecd6d40c37c4a8d708f',
    f'{STAGE2}/score/spans.csv': '079b3eb85a6aeab60890b240ef6f5079755c0a9e6a2938432857af5f155b8ad0',
    'runs/pv4-refit-20261225/refit/P_v4_train_oof.npz':
        '08a7a7941e9db6535d79ea9739ea33c6436db1dec83ad18dee06aff15613edf7',
    'runs/pv4-refit-20261225/refit/P_v4_inner_val.npz':
        '482b8a2311bc644281fd9d4b888e4b2f82f58656a378749f24ce3e32f29fe207',
    'runs/pv4-refit-20261225/refit/refit.json': rr.REFIT_SHA256,
    'runs/jepa-wp0-20261225/split_manifest.json': WP0_MANIFEST_SHA256,
    'runs/never-found-20261230/measure/measures.csv':
        'ab7226682e1cfbe5922df394afe189466daa38531663a15e2f7546c6502aad10',
    'runs/strong-span-trace-20261230/detail.json':
        '1dae74bbef428a2d20dd2fc2d2c57a1cbb7f42005b89c751d21c7ee83910cab6',
}
PARTS = ('train', 'inner_val')
SEEDS = (0, 1, 2, 3, 4)
EPS = 0.0
EPS_SENSITIVITY = (-2.0, -4.0)
GATE = {'train': 10, 'inner_val': 5, 'positive_seeds': 4, 'off_power_ratio': 1.25}
MARKER = 'SCREEN_MARKER'
CODE = ('subgrid/chain_significance.py', 'tests/test_chain_significance.py')


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- pure pieces (tested on synthetic data) ----------

def weighted_median(values, weights):
    """Smallest value at which the cumulative weight reaches half the total."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    require(len(v) and w.sum() > 0, 'weighted_median needs positive weights')
    order = np.argsort(v, kind='stable')
    cum = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cum, 0.5 * cum[-1])])


def null_model(p, valid):
    """The frozen a-contrario null of linear_v4.extract_lines: q_tau over valid cells, one test per cell x angle."""
    p0 = np.nan_to_num(p)
    q_by_tau = {tau: float(np.mean(p0[valid] >= tau)) for tau in v4.TAUS}
    return p0, q_by_tau, float(np.log10(valid.size * v4.N_ANG))


def chain_nfa(line, segs, ids, p0, t, q_by_tau, n_tests_log10):
    """log10 NFA of a whole linked path. Samples every 20 m along the path, bridges included; the flank offset uses
    the length-weighted median width of its pieces."""
    width = weighted_median([segs[i]['width_m'] for i in ids], [segs[i]['geom'].length for i in ids])
    return v4.nfa_log10(line, p0, t, q_by_tau, n_tests_log10, width / 2)


def arm_paths(arm, p, valid, t, search):
    """Pieces and linked paths of an arm. For C every path carries its chain NFA; filtering by eps is separate."""
    require(arm in ('B', 'C'), f'Unknown arm {arm}')
    segs = v5.extract_nms(p, valid, t, eps_log10=0.0) if arm == 'B' else v5.extract_nms(p, valid, t, keep_all=True)
    pieces = [s['geom'] for s in segs]
    linked = list(jc.lc.paths(pieces, search['gap_factor'] * search['span_m']))
    if arm == 'C':
        p0, q, n = null_model(p, valid)
        linked = [(ln, dict(meta, chain_nfa_log10=chain_nfa(ln, segs, meta['fragments'], p0, t, q, n)[0]))
                  for ln, meta in linked]
    return pieces, linked


def keep(linked, eps):
    return [(ln, m) for ln, m in linked if m['chain_nfa_log10'] < eps]


def score_paths(it, pieces, linked, spans, power, hv, km2, search):
    """jepa_compare.score_map from the linked paths on. For arm B the result must equal score_map exactly."""
    lines = [ln for ln, _ in linked]
    observed = [MultiLineString([pieces[i] for i in meta['fragments']]) for _, meta in linked]
    order, rows = jc.rank_paths(it, lines)
    pts = jc.span_points(spans)
    out = {'paths': len(lines), 'candidate_km': sum(r['length'] for r in rows) / 1000}
    tol, tol2 = search['tolerance_m'], search['sensitivity_tolerance_m']
    out['all'] = jc.covered(lines, pts, tol).tolist()
    alt = search.get('sensitivity_budget_km_per_km2', search['historical_budget_km_per_km2'])
    chosen_primary = np.zeros(len(lines), bool)
    for label, rate in (('primary', search['budget_km_per_km2']), ('sensitivity', alt)):
        budget_m = rate * km2 * 1000
        for rule, skip in (('stop', False), ('skip', True)):
            ch = jc.shortlist(order, rows, budget_m, skip)
            sel = [lines[i] for i in np.flatnonzero(ch)]
            key = f'{label}_{rule}'
            out[key] = jc.covered(sel, pts, tol).tolist()
            out[f'{key}_km'] = float(sum(ln.length for ln in sel) / 1000)
            out[f'{key}_allowed_km'] = budget_m / 1000
            if key == 'primary_stop':
                chosen_primary = ch
                out['primary_stop_60m'] = jc.covered(sel, pts, tol2).tolist()
                out['primary_stop_unbridged'] = jc.covered([observed[i] for i in np.flatnonzero(ch)], pts, tol).tolist()
                out['empty_shortlist'] = not sel
                near = power.buffer(tol) if power is not None else None
                out['off_power_km'] = float(sum((ln.difference(near) if near is not None else ln).length
                                                for ln in sel) / 1000)
                fj = 0
                for i in np.flatnonzero(ch):
                    for br in jc.bridges(lines[i], [pieces[j] for j in linked[i][1]['fragments']]):
                        e0, e1 = shapely.Point(br.coords[0]), shapely.Point(br.coords[-1])
                        for x, z in ((e0, e1), (e1, e0)):
                            if (hv is not None and x.distance(hv) <= tol
                                    and (power is None or z.distance(power) > tol)):
                                fj += 1
                                break
                out['false_join_proxy'] = fj
    return out, {'order': order, 'rows': rows, 'chosen': chosen_primary}


def path_table(linked, pieces, extra, power, tol, las_item=None):
    """One row per candidate path; bridges, off-power length and reference class for shortlisted paths."""
    rank = {i: r for r, i in enumerate(extra['order'])}
    near = power.buffer(tol) if power is not None else None
    table = []
    for i, (ln, meta) in enumerate(linked):
        row = {'path': i, 'rank': rank[i], 'length_m': ln.length, 'road_median': extra['rows'][i]['road_median'],
               'fragments': len(meta['fragments']), 'gaps_m': float(sum(meta['gaps_m'])),
               'observed_fraction': meta['observed_fraction'], 'chain_nfa_log10': meta.get('chain_nfa_log10'),
               'shortlisted': bool(extra['chosen'][i])}
        if row['shortlisted']:
            brs = jc.bridges(ln, [pieces[j] for j in meta['fragments']])
            row.update(bridges=len(brs), bridge_m=float(sum(b.length for b in brs)),
                       bridge_coords=[[list(map(float, b.coords[0])), list(map(float, b.coords[-1]))] for b in brs],
                       off_power_m=float((ln.difference(near) if near is not None else ln).length),
                       reference=las.seg_truth({'geom': ln}, las_item) if las_item is not None else None)
        table.append(row)
    return table


def reference_group(cls):
    return 'power' if cls in ('power_hv', 'power_mv') else 'road' if cls == 'road' else 'other'


def gate(per_seed, systems_sum, components_sum, off_power):
    """D3. per_seed[part] = [C - B shortlisted for seeds 0-4]; systems_sum[part][system] and components_sum[part][c]
    = the summed difference with that system or component omitted; off_power = (B km, C km), pooled."""
    out = {}
    for part in PARTS:
        diffs = per_seed[part]
        out[part] = {'sum': int(sum(diffs)), 'positive_seeds': int(sum(d > 0 for d in diffs)),
                     'sum_ok': sum(diffs) >= GATE[part], 'seeds_ok': sum(d > 0 for d in diffs) >= GATE['positive_seeds'],
                     'omit_system_min': min(systems_sum[part].values()),
                     'omit_ok': all(v > 0 for v in systems_sum[part].values())}
        if part == 'inner_val':
            out[part]['omit_component_min'] = min(components_sum[part].values())
            out[part]['omit_ok'] = out[part]['omit_ok'] and all(v > 0 for v in components_sum[part].values())
    b, c = off_power
    out['off_power'] = {'B_km': b, 'C_km': c, 'ratio': c / b if b else None,
                        'ok': c <= GATE['off_power_ratio'] * b}
    out['met'] = bool(all(out[p]['sum_ok'] and out[p]['seeds_ok'] and out[p]['omit_ok'] for p in PARTS)
                      and out['off_power']['ok'])
    return out


# ---------- inputs ----------

class Inputs:
    """Pinned inputs and per-area context for the 16 training and 8 inner areas. Opens no outer map."""

    def __init__(self, with_las=False):
        self.digests = {}
        for rel, digest in PINNED.items():
            self.check(ROOT / rel, digest)
        self.protocol2 = load(ROOT / STAGE2 / 'stage/protocol.json')
        self.search = self.protocol2['search']
        self.fits = load(ROOT / STAGE2 / 'fits/fits.json')
        self.m = load(jc.WP0 / 'split_manifest.json')
        refit = load(jc.REFIT / 'refit.json')
        self.parts = {p: self.protocol2['areas'][p] for p in PARTS}
        reg = {a['aoi_id']: a for a in load(self.check(rr.REGISTRY, self.m['registry_sha256']))['aois']}
        self.context, self.las_items = {}, {}
        for p in PARTS:
            for aid in self.parts[p]:
                item, power = s0.area_inputs(reg[aid], self.m['areas'][aid], refit, self.check)
                _, hv = jc.osm_lines(reg[aid])
                t = item['transform']
                km2 = float(item['valid'].sum()) * abs(t[0] * t[4]) / 1e6
                self.context[aid] = (item, power, hv, km2)
                if with_las:
                    self.check(Path(reg[aid]['labels']) / f'{aid}.npz')
                    self.check(Path(reg[aid]['labels']) / f'{aid}_reference_epsg3301.geojson')
                    self.las_items[aid] = las.load_item(reg[aid])
        with (ROOT / STAGE2 / 'score/spans.csv').open(newline='') as fh:
            self.released = {(r['map'], r['partition'], r['area'], r['pair']): r for r in csv.DictReader(fh)
                             if r['map'].startswith('A0_s') and r['partition'] in PARTS}

    def check(self, path, expected=None):
        d = sha(path)
        require(expected is None or d == expected, f'Input changed: {path}')
        self.digests[str(Path(path).resolve().relative_to(ROOT))] = d
        return path

    def map_file(self, seed, part):
        if seed == 0:
            rel = {'train': 'runs/pv4-refit-20261225/refit/P_v4_train_oof.npz',
                   'inner_val': 'runs/pv4-refit-20261225/refit/P_v4_inner_val.npz'}[part]
            return self.check(ROOT / rel, PINNED[rel])
        name = f'A0_s{seed}_{part}.npz'
        return self.check(ROOT / STAGE2 / 'fits' / name, self.fits['maps_sha256'][name])

    def spans(self, aid):
        return self.m['areas'][aid]['spans']

    @staticmethod
    def pair(span):
        return '-'.join(map(str, sorted(span['nodes'])))


# ---------- Stage 0: reproduce ----------

def reproduce(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    inp = Inputs()
    checked = {}
    for seed in SEEDS:
        for part in PARTS:
            label = f'A0_s{seed}'
            n_all = n_short = 0
            with np.load(inp.map_file(seed, part)) as z:
                require(sorted(z.files) == sorted(inp.parts[part]), f'Wrong areas in {label} {part}')
                for aid in inp.parts[part]:
                    item, power, hv, km2 = inp.context[aid]
                    spans = inp.spans(aid)
                    if not spans:
                        continue
                    ref = jc.score_map(item, z[aid], spans, power, hv, km2, inp.search)
                    pieces, linked = arm_paths('B', z[aid], item['valid'], item['transform'], inp.search)
                    mine, _ = score_paths(item, pieces, linked, spans, power, hv, km2, inp.search)
                    require(mine == ref, f'Arm B differs from score_map: {label} {part} {aid}')
                    for span, a, s in zip(spans, mine['all'], mine['primary_stop'], strict=True):
                        r = inp.released[label, part, aid, inp.pair(span)]
                        require((int(r['all']), int(r['primary_stop'])) == (int(a), int(s)),
                                f'Arm B differs from the released flags: {label} {part} {aid} {inp.pair(span)}')
                    n_all += sum(mine['all'])
                    n_short += sum(mine['primary_stop'])
            checked[f'{label}/{part}'] = {'candidates': int(n_all), 'shortlisted': int(n_short)}
            print(label, part, checked[f'{label}/{part}'], flush=True)
    out.mkdir(parents=True)
    save(out / 'reproduce.json', {'created_utc': now(), 'source_commit': commit(),
                                  'code_sha256': {c: sha(ROOT / c) for c in CODE},
                                  'protocol_sha256': sha(ROOT / PROTOCOL), 'inputs_sha256': inp.digests,
                                  'counts': checked, 'reproduced': True,
                                  'note': 'Arm B equals jepa_compare.score_map and the released Stage 2 all and '
                                          'primary_stop flags for A0 seeds 0-4. Arm C was not run on any real map.'})


# ---------- Stage 1: freeze and screen ----------

def uncommitted():
    r = subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests', PROTOCOL], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def freeze(rep, out):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = uncommitted()
    require(not dirty, f'Commit the code and protocol before freezing:\n{dirty}')
    record = load(rep / 'reproduce.json')
    require(record.get('reproduced') is True, 'Stage 0 did not reproduce arm B')
    require(record['code_sha256'] == {c: sha(ROOT / c) for c in CODE}, 'Code changed since the reproduction')
    inp = Inputs(with_las=True)
    out.mkdir(parents=True)
    save(out / 'freeze.json', {
        'created_utc': now(), 'source_commit': commit(), 'code_sha256': {c: sha(ROOT / c) for c in CODE},
        'protocol_sha256': sha(ROOT / PROTOCOL),
        'protocol_matches_approved_revision': sha(ROOT / PROTOCOL) == APPROVED_PROTOCOL_SHA256,
        'reproduce_sha256': sha(rep / 'reproduce.json'), 'reproduce_dir': str(rep.resolve()),
        'inputs_sha256': inp.digests, 'eps': EPS, 'eps_sensitivity': list(EPS_SENSITIVITY), 'gate': GATE})


def claim(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, 'w') as fh:
        fh.write(text)


def screen(frz, out):
    rec = load(frz / 'freeze.json')
    require(rec['code_sha256'] == {c: sha(ROOT / c) for c in CODE}, 'Code changed since the freeze')
    require(not out.exists(), f'Choose a new directory: {out}')
    claim(frz / MARKER, f'screen started {now()} from freeze {sha(frz / "freeze.json")}\n')
    inp = Inputs(with_las=True)
    require(inp.digests == rec['inputs_sha256'], 'Inputs changed since the freeze')
    out.mkdir(parents=True)
    arms = [('B', None), ('C', EPS)] + [('C', e) for e in EPS_SENSITIVITY]
    flags, tables, totals = [], [], []
    for seed in SEEDS:
        for part in PARTS:
            label = f'A0_s{seed}'
            with np.load(inp.map_file(seed, part)) as z:
                for aid in inp.parts[part]:
                    item, power, hv, km2 = inp.context[aid]
                    spans = inp.spans(aid)
                    if not spans:
                        continue
                    built = {a: arm_paths(a, z[aid], item['valid'], item['transform'], inp.search) for a in ('B', 'C')}
                    for arm, eps in arms:
                        pieces, linked = built[arm]
                        linked = linked if arm == 'B' else keep(linked, eps)
                        res, extra = score_paths(item, pieces, linked, spans, power, hv, km2, inp.search)
                        name = 'B' if arm == 'B' else f'C@{eps:g}'
                        for j, span in enumerate(spans):
                            flags.append({'map': label, 'partition': part, 'area': aid, 'pair': inp.pair(span),
                                          'arm': name, **{k: int(res[k][j]) for k in
                                                          ('all', 'primary_stop', 'primary_stop_60m',
                                                           'primary_stop_unbridged')}})
                        table = path_table(linked, pieces, extra, power, inp.search['tolerance_m'],
                                           inp.las_items[aid] if eps in (None, EPS) else None)
                        tables += [dict(r, map=label, partition=part, area=aid, arm=name) for r in table]
                        totals.append({'map': label, 'partition': part, 'area': aid, 'arm': name,
                                       **{k: res[k] for k in ('paths', 'candidate_km', 'primary_stop_km',
                                                              'primary_stop_allowed_km', 'off_power_km',
                                                              'false_join_proxy', 'empty_shortlist')}})
            print(label, part, 'screened', flush=True)
    save(out / 'raw.json', {'note': 'raw per-span flags, path tables and area totals, saved before any summary',
                            'flags': flags, 'paths': tables, 'totals': totals})
    with (ROOT / 'runs/never-found-20261230/measure/measures.csv').open(newline='') as fh:
        strong = [r['key'] for r in csv.DictReader(fh) if r['group'] == 'G2' and r['never_found'] == 'True'
                  and r['strong_A0_s0'] == 'True']
    detail = load(ROOT / 'runs/strong-span-trace-20261230/detail.json')
    pre = [s['key'] for s in detail['spans'] if s['key'] in strong
           and all(x in ('kept', 'piece') for x in s['position_steps'])]
    require((len(strong), len(pre)) == (26, 11), 'Strong-span lists differ from the trace')
    summary = summarise(flags, tables, totals, inp.released, strong, pre)
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'freeze_sha256': sha(frz / 'freeze.json'),
                                'raw_sha256': sha(out / 'raw.json'), **summary})
    save(out / 'result.json', {'freeze_sha256': sha(frz / 'freeze.json'),
                               'outputs_sha256': {f: sha(out / f) for f in ('raw.json', 'summary.json')},
                               'gate_met': summary['gate']['met']})
    print('gate', summary['gate'])


def summarise(flags, tables, totals, released, strong, pre):
    """released: {(map, partition, area, pair): Stage 2 row with system and component}. strong and pre: the 26 strong
    never-found G2 span keys and the 11 of them with pieces before the cut (descriptive only)."""
    meta = {}
    for (lab, part, aid, pair), r in released.items():
        if lab == 'A0_s0':
            meta[part, aid, pair] = (f"{part}/{r['system']}", r['component'])
    arms = sorted({f['arm'] for f in flags})
    count = Counter()
    for f in flags:
        for k in ('all', 'primary_stop', 'primary_stop_60m', 'primary_stop_unbridged'):
            count[f['arm'], f['map'], f['partition'], k] += f[k]
    by_arm = {a: {f'A0_s{s}/{p}': {k: count[a, f'A0_s{s}', p, k] for k in
                                   ('all', 'primary_stop', 'primary_stop_60m', 'primary_stop_unbridged')}
                  for s in SEEDS for p in PARTS} for a in arms}

    def diff(part, seed, drop=lambda key: False):
        tot = {'B': 0, 'C@0': 0}
        for f in flags:
            if f['partition'] == part and f['map'] == f'A0_s{seed}' and f['arm'] in tot \
                    and not drop(meta[part, f['area'], f['pair']]):
                tot[f['arm']] += f['primary_stop']
        return tot['C@0'] - tot['B']

    per_seed = {p: [diff(p, s) for s in SEEDS] for p in PARTS}
    systems = {p: sorted({v[0] for (q, _, _), v in meta.items() if q == p}) for p in PARTS}
    comps = {p: sorted({v[1] for (q, _, _), v in meta.items() if q == p}) for p in PARTS}
    systems_sum = {p: {s: sum(diff(p, k, lambda v, s=s: v[0] == s) for k in SEEDS) for s in systems[p]} for p in PARTS}
    comps_sum = {p: {c: sum(diff(p, k, lambda v, c=c: v[1] == c) for k in SEEDS) for c in comps[p]} for p in PARTS}
    off = {a: sum(t['off_power_km'] for t in totals if t['arm'] == a) for a in arms}
    result = gate(per_seed, systems_sum, comps_sum, (off['B'], off['C@0']))
    ref_km = {a: {} for a in arms}
    for r in tables:
        if r['shortlisted'] and r.get('reference') is not None:
            g = reference_group(r['reference'])
            ref_km[r['arm']][g] = ref_km[r['arm']].get(g, 0.0) + r['length_m'] / 1000
    bridges = {a: {'count': sum(r.get('bridges', 0) for r in tables if r['arm'] == a and r['shortlisted']),
                   'km': sum(r.get('bridge_m', 0.0) for r in tables if r['arm'] == a and r['shortlisted']) / 1000}
               for a in arms}
    recovered = {}
    for a in arms:
        for name, keys in (('strong_never_found_26', strong), ('pieces_before_cut_11', pre)):
            hit = {(f['area'] + ':' + f['pair']) for f in flags if f['arm'] == a and f['map'] == 'A0_s0'
                   and f['primary_stop']}
            recovered.setdefault(a, {})[name] = sum(k in hit for k in keys)
    lost = sorted({(f['map'], f['partition'], f['area'], f['pair']) for f in flags if f['arm'] == 'B' and f['primary_stop']}
                  - {(f['map'], f['partition'], f['area'], f['pair']) for f in flags if f['arm'] == 'C@0'
                     and f['primary_stop']})
    return {'gate': result, 'per_seed_difference': per_seed, 'omit_system': systems_sum, 'omit_component': comps_sum,
            'by_arm': by_arm, 'off_power_km': off, 'shortlist_km_by_reference': ref_km, 'shortlist_bridges': bridges,
            'descriptive_recovery_seed0': recovered, 'lost_by_C': [list(x) for x in lost],
            'note': 'eps -2 and -4 and the 60 m results are sensitivities and cannot meet the gate. The strong-span '
                    'recovery is descriptive and never enters the gate.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('reproduce').add_argument('--out', type=Path, required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--reproduce', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('screen')
    f.add_argument('--freeze', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'reproduce':
        reproduce(args.out)
    elif args.cmd == 'freeze':
        freeze(args.reproduce, args.out)
    else:
        screen(args.freeze, args.out)


if __name__ == '__main__':
    main()
