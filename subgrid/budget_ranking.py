"""Rank candidate paths by evidence rather than length. See tasks/Budget-Ranking.md (revision 1).

Commands (run from the repository root, each into a new directory)
  reproduce --out DIR               Stage 0. Arm F must equal the released flags on every map: Stage 2 on A0 seeds
                                    0-4 (M1), the chain screen's C@0 (M2) and the shared-corridor S and U (M3).
                                    E and D must have the same candidates as F. No E, F-skip or D shortlist is
                                    counted or saved.
  freeze --reproduce DIR --out DIR  refuses uncommitted code or protocol and a failed reproduction
  screen --freeze DIR --out DIR     Stage 1, once: every arm on every map. Raw flags and path tables are saved
                                    before any summary, then the gate (D4)

Arms share each map's candidate paths, budget (0.5572 km per valid km^2), 40 m scoring and tolerances:
  F       length x (1 - median MOSS road probability), stop         (the frozen search)
  F-skip  the same score, skip
  E       observed length x mean map value along the observed pieces x (1 - road), skip
  D       observed share x mean map value x (1 - road), skip         (sensitivity, never chosen)
No outer map is opened.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiLineString

from subgrid import chain_significance as cs
from subgrid import jepa_compare as jc
from subgrid import linear_v4 as v4
from subgrid import moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha

ROOT = jc.ROOT
PROTOCOL = 'tasks/Budget-Ranking.md'
APPROVED_PROTOCOL_SHA256 = 'daf3f46ae49b764270b0082a16f40e26b663a5ddd1d6414d56763fd12e7bbcbb'
CHAIN = 'runs/chain-significance-20261230/screen'
SHARED = 'runs/shared-corridor-training-20261230/run'
PINNED = {
    f'{CHAIN}/raw.json': 'fb14a2046ee5b05c6bcffaf0192233b1d03b4ce8e84825c75eb49a43c7d3e648',
    f'{SHARED}/raw.json': '7ea16536d2058cb82a61df2abb58cf8ba27b102a66d1251501f69d0c92702d76',
    f'{SHARED}/fits.json': 'fe80dec6da18a014d8b9131e663d293abb744b57368ac4740fc7ab3f14831963',
}
G1 = ['dev_01', 'dev_04', 'dev_05', 'dev_19']
SEEDS = (0, 1, 2, 3, 4)
ARMS = {'F': ('length', False), 'F-skip': ('length', True), 'E': ('evidence', True), 'D': ('density', True)}
STEP_M = 10.0
GATE = {'pooled': 20, 'positive_seeds': 4, 'off_power_ratio': 1.10}
FLAGS = ('all', 'primary', 'primary_60m', 'primary_unbridged')
MARKER = 'SCREEN_MARKER'
CODE = ('subgrid/budget_ranking.py', 'tests/test_budget_ranking.py')


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- pure pieces (tested on synthetic data) ----------

def mean_value(p, t, pieces):
    """Mean map value every 10 m along the observed pieces; 0 if no sample is finite."""
    vals = []
    for g in pieces:
        s = np.arange(STEP_M / 2, g.length, STEP_M) if g.length > STEP_M else np.array([g.length / 2])
        xy = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
        vals.append(v4.sample_raster(p, xy, t))
    v = np.concatenate(vals) if vals else np.array([])
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else 0.0


def scores(rows, kind):
    """rows: dicts with length, observed_m, mean_value and road_median."""
    out = []
    for r in rows:
        keep = 1 - r['road_median']
        if kind == 'length':
            out.append(r['length'] * keep)
        elif kind == 'evidence':
            out.append(r['observed_m'] * r['mean_value'] * keep)
        elif kind == 'density':
            out.append((r['observed_m'] / r['length'] if r['length'] else 0.0) * r['mean_value'] * keep)
        else:
            raise SystemExit(f'Unknown score {kind}')
    return out


def order_of(score):
    """Highest first; ties keep path order, as jepa_compare.rank_paths does."""
    return sorted(range(len(score)), key=lambda k: -score[k])


def gate(m1, families, per_seed, omit, off):
    """D4. m1: {part: E - F summed}; families: {C, S, U: E - F summed}; per_seed: [pooled M2+M3 E - F per seed];
    omit: {unit: pooled M2+M3 sum with that system or component omitted}; off: (F km, E km) pooled over all maps."""
    pooled = sum(families.values())
    c = {'m1_train': m1['train'] >= 0, 'm1_inner': m1['inner_val'] >= 0,
         'pooled': pooled >= GATE['pooled'], 'each_family': all(v > 0 for v in families.values()),
         'seeds': sum(d > 0 for d in per_seed) >= GATE['positive_seeds'],
         'omit': bool(omit) and all(v > 0 for v in omit.values()),
         'off_power': off[1] <= GATE['off_power_ratio'] * off[0] + 1e-12}
    return {'conditions': c, 'pooled': pooled, 'families': families, 'per_seed': per_seed, 'm1': m1,
            'omit_min': min(omit.values()) if omit else None,
            'off_power': {'F_km': off[0], 'E_km': off[1], 'ratio': off[1] / off[0] if off[0] else None},
            'met': all(c.values())}


# ---------- one map ----------

def path_rows(item, p, pieces, linked):
    """Shared per-path quantities: the frozen ranking rows plus observed length and mean map value."""
    lines = [ln for ln, _ in linked]
    order_f, rows = jc.rank_paths(item, lines)
    for (ln, meta), r in zip(linked, rows):
        own = [pieces[i] for i in meta['fragments']]
        r['observed_m'] = float(sum(g.length for g in own))
        r['mean_value'] = mean_value(p, item['transform'], own)
    return order_f, rows


def score_map(item, p, pieces, linked, spans, power, km2, search, las_item=None):
    """Every arm on one map's candidate paths. Returns ({arm: per-span flags and totals}, path table)."""
    lines = [ln for ln, _ in linked]
    observed = [MultiLineString([pieces[i] for i in meta['fragments']]) for _, meta in linked]
    order_f, rows = path_rows(item, p, pieces, linked)
    pts = jc.span_points(spans)
    tol, tol2 = search['tolerance_m'], search['sensitivity_tolerance_m']
    budget_m = search['budget_km_per_km2'] * km2 * 1000
    near = power.buffer(tol) if power is not None else None
    cand = jc.covered(lines, pts, tol).tolist()
    out, chosen_by = {}, {}
    for arm, (kind, skip) in ARMS.items():
        order = order_f if kind == 'length' else order_of(scores(rows, kind))
        ch = jc.shortlist(order, rows, budget_m, skip)
        idx = np.flatnonzero(ch)
        sel = [lines[i] for i in idx]
        brs = [b for i in idx for b in jc.bridges(lines[i], [pieces[j] for j in linked[i][1]['fragments']])]
        out[arm] = {'all': cand, 'primary': jc.covered(sel, pts, tol).tolist(),
                    'primary_60m': jc.covered(sel, pts, tol2).tolist(),
                    'primary_unbridged': jc.covered([observed[i] for i in idx], pts, tol).tolist(),
                    'paths': len(lines), 'shortlisted_paths': int(len(idx)),
                    'used_km': float(sum(ln.length for ln in sel) / 1000), 'allowed_km': budget_m / 1000,
                    'off_power_km': float(sum((ln.difference(near) if near is not None else ln).length
                                              for ln in sel) / 1000),
                    'bridges': len(brs), 'bridge_km': float(sum(b.length for b in brs) / 1000),
                    'median_length_m': float(np.median([ln.length for ln in sel])) if sel else None,
                    'empty': not sel, 'over_budget_paths': int(sum(r['length'] > budget_m for r in rows))}
        chosen_by[arm] = ch
    table = []
    for i, r in enumerate(rows):
        row = {'path': i, 'length_m': r['length'], 'observed_m': r['observed_m'], 'mean_value': r['mean_value'],
               'road_median': r['road_median'], **{f'in_{a}': bool(chosen_by[a][i]) for a in ARMS}}
        if las_item is not None and any(chosen_by[a][i] for a in ARMS):
            row['reference'] = las.seg_truth({'geom': lines[i]}, las_item)
        table.append(row)
    return out, table


# ---------- inputs and maps ----------

class Inputs(cs.Inputs):
    """Chain-significance inputs (Stage 2, refit, WP0, MOSS, released flags) plus the chain and shared raw records
    and the shared-corridor maps."""

    def __init__(self, with_las=False):
        super().__init__(with_las=with_las)
        for rel, h in PINNED.items():
            self.check(ROOT / rel, h)
        self.units = load(ROOT / SHARED / 'fits.json')['units']

    def shared_map(self, fit, arm, seed):
        name = f'{fit}_{arm}_s{seed}.npz'
        return self.check(ROOT / SHARED / 'maps' / name, self.units[name]['sha256'])


def maps(inp):
    """(set, family, label, partition, areas, open map file, path kind) for every map in M1, M2 and M3."""
    out = []
    for seed in SEEDS:
        for part in cs.PARTS:
            areas = inp.parts[part]
            out.append(('M1', 'A0', f'A0_s{seed}', part, areas, lambda s=seed, q=part: inp.map_file(s, q), 'B'))
            out.append(('M2', 'C', f'A0_s{seed}', part, areas, lambda s=seed, q=part: inp.map_file(s, q), 'C'))
        for arm in ('S', 'U'):
            out.append(('M3', arm, f'{arm}_s{seed}', 'train', G1,
                        lambda s=seed, a=arm: inp.shared_map('fold_0', a, s), 'B'))
            out.append(('M3', arm, f'{arm}_s{seed}', 'inner_val', inp.parts['inner_val'],
                        lambda s=seed, a=arm: inp.shared_map('final', a, s), 'B'))
    return out


def paths_for(kind, p, item, search):
    if kind == 'B':
        return cs.arm_paths('B', p, item['valid'], item['transform'], search)
    pieces, linked = cs.arm_paths('C', p, item['valid'], item['transform'], search)
    return pieces, cs.keep(linked, cs.EPS)


def released_flags():
    """{(set, label, partition, area, pair): (all, primary_stop, 60m, unbridged) or (all, primary_stop)}."""
    ref = {}
    for f in load(ROOT / CHAIN / 'raw.json')['flags']:
        if f['arm'] == 'C@0':
            ref['M2', f['map'], f['partition'], f['area'], f['pair']] = (
                f['all'], f['primary_stop'], f['primary_stop_60m'], f['primary_stop_unbridged'])
    raw = load(ROOT / SHARED / 'raw.json')
    for part, key in (('train', 'g1'), ('inner_val', 'inner')):
        for label, rec in raw[key].items():
            arm, seed = label.split('/')
            if arm not in ('S', 'U'):
                continue
            for k, f in rec['flags'].items():
                aid, pair = k.split(':')
                ref['M3', f'{arm}_{seed}', part, aid, pair] = (f['all'], f['primary_stop'], f['primary_stop_60m'],
                                                              f['primary_stop_unbridged'])
    return ref


def run_maps(inp, keep_arms, las_items=None):
    """Score every map. keep_arms: the arms whose flags are returned; F is always checked against the records."""
    ref = released_flags()
    flags, totals, tables, checked = [], [], [], Counter()
    for set_, fam, label, part, areas, open_map, kind in maps(inp):
        with np.load(open_map()) as z:
            for aid in areas:
                item, power, hv, km2 = inp.context[aid]
                spans = inp.spans(aid)
                if not spans:
                    continue
                p = z[aid]
                pieces, linked = paths_for(kind, p, item, inp.search)
                res, table = score_map(item, p, pieces, linked, spans, power, km2, inp.search,
                                       las_items.get(aid) if las_items else None)
                for arm in ARMS:
                    require(res[arm]['all'] == res['F']['all'], f'Candidates differ for {arm}: {label} {aid}')
                for j, span in enumerate(spans):
                    pair = inp.pair(span)
                    f = res['F']
                    if set_ == 'M1':
                        r = inp.released[label, part, aid, pair]
                        expect = (int(r['all']), int(r['primary_stop']))
                        got = (int(f['all'][j]), int(f['primary'][j]))
                    else:
                        expect = ref[set_, label, part, aid, pair]
                        got = tuple(int(f[k][j]) for k in FLAGS)
                    require(got == expect, f'F differs from the released flags: {set_} {fam} {label} {part} {aid} '
                                           f'{pair}')
                    checked[set_] += 1
                    for arm in keep_arms:
                        flags.append({'set': set_, 'family': fam, 'map': label, 'partition': part, 'area': aid,
                                      'pair': pair, 'arm': arm, **{k: int(res[arm][k][j]) for k in FLAGS}})
                for arm in keep_arms:
                    totals.append({'set': set_, 'family': fam, 'map': label, 'partition': part, 'area': aid,
                                   'arm': arm, **{k: v for k, v in res[arm].items() if k not in FLAGS}})
                if las_items is not None:
                    tables += [dict(r, set=set_, family=fam, map=label, partition=part, area=aid) for r in table]
        print(set_, fam, label, part, 'done', flush=True)
    return flags, totals, tables, dict(checked)


# ---------- Stage 0 ----------

def reproduce(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    inp = Inputs()
    flags, totals, _, checked = run_maps(inp, keep_arms=('F',))
    counts = Counter()
    for f in flags:
        counts[f"{f['set']}/{f['family']}/{f['map']}/{f['partition']}/all"] += f['all']
        counts[f"{f['set']}/{f['family']}/{f['map']}/{f['partition']}/primary"] += f['primary']
    out.mkdir(parents=True)
    save(out / 'reproduce.json', {'created_utc': now(), 'source_commit': commit(),
                                  'code_sha256': {c: sha(ROOT / c) for c in CODE},
                                  'protocol_sha256': sha(ROOT / PROTOCOL), 'inputs_sha256': inp.digests,
                                  'spans_checked': checked, 'F_counts': dict(counts), 'reproduced': True,
                                  'note': 'F equals the released flags on every map, and E, F-skip and D have the '
                                          'same candidates as F. No E, F-skip or D shortlist was counted or saved.'})
    print('reproduced', checked)


# ---------- Stage 1 ----------

def uncommitted():
    r = subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests', PROTOCOL], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def freeze(rep, out):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = uncommitted()
    require(not dirty, f'Commit the code and protocol before freezing:\n{dirty}')
    record = load(rep / 'reproduce.json')
    code = {c: sha(ROOT / c) for c in CODE}
    require(record.get('reproduced') is True and record['code_sha256'] == code, 'Stage 0 did not reproduce, or the '
                                                                                'code changed since')
    inp = Inputs(with_las=True)
    out.mkdir(parents=True)
    save(out / 'freeze.json', {'created_utc': now(), 'source_commit': commit(), 'code_sha256': code,
                               'protocol_sha256': sha(ROOT / PROTOCOL),
                               'protocol_matches_approved_revision': sha(ROOT / PROTOCOL) == APPROVED_PROTOCOL_SHA256,
                               'reproduce_sha256': sha(rep / 'reproduce.json'), 'inputs_sha256': inp.digests,
                               'arms': {a: list(v) for a, v in ARMS.items()}, 'gate': GATE})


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
    flags, totals, tables, checked = run_maps(inp, keep_arms=tuple(ARMS), las_items=inp.las_items)
    save(out / 'raw.json', {'note': 'raw per-span flags, area totals and path tables, saved before any summary',
                            'spans_checked': checked, 'flags': flags, 'totals': totals, 'paths': tables})
    summary = summarise(flags, totals, tables, inp.released)
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'freeze_sha256': sha(frz / 'freeze.json'),
                                'raw_sha256': sha(out / 'raw.json'), **summary})
    save(out / 'result.json', {'freeze_sha256': sha(frz / 'freeze.json'),
                               'outputs_sha256': {f: sha(out / f) for f in ('raw.json', 'summary.json')},
                               'gate_met': summary['gate']['met']})
    print('gate', summary['gate'])


def summarise(flags, totals, tables, released):
    """released: {(map, partition, area, pair): Stage 2 row}; its A0_s0 rows give each span's system and component."""
    meta = {}
    for (lab, part, aid, pair), r in released.items():
        if lab == 'A0_s0':
            meta[part, aid, pair] = (f"{part}/{r['system']}", f"{part}/{r['component']}")
    count = Counter()
    for f in flags:
        for k in FLAGS:
            count[f['set'], f['family'], f['map'], f['partition'], f['arm'], k] += f[k]
    groups = sorted({(f['set'], f['family'], f['partition']) for f in flags})
    by_arm = {f'{s}/{fam}/{part}': {a: {k: [count[s, fam, (f'A0_s{n}' if fam in ('A0', 'C') else f'{fam}_s{n}'),
                                                   part, a, k] for n in SEEDS] for k in FLAGS} for a in ARMS}
              for s, fam, part in groups}

    def diff(keep, seeds=SEEDS):
        tot = Counter()
        for f in flags:
            if f['arm'] in ('E', 'F') and int(f['map'].rsplit('_s', 1)[1]) in seeds and keep(f):
                tot[f['arm']] += f['primary']
        return tot['E'] - tot['F']

    stress = lambda f: f['set'] in ('M2', 'M3')
    m1 = {p: diff(lambda f, p=p: f['set'] == 'M1' and f['partition'] == p) for p in cs.PARTS}
    families = {fam: diff(lambda f, fam=fam: stress(f) and f['family'] == fam) for fam in ('C', 'S', 'U')}
    per_seed = [diff(stress, seeds=(n,)) for n in SEEDS]
    units = sorted({v[0] for k, v in meta.items() if k[0] == 'train'} | {v[1] for k, v in meta.items()
                                                                       if k[0] == 'inner_val'})

    def omitted(u):
        return diff(lambda f: stress(f) and u not in meta[f['partition'], f['area'], f['pair']])

    omit = {u: omitted(u) for u in units}
    off = {a: sum(t['off_power_km'] for t in totals if t['arm'] == a) for a in ARMS}
    result = gate(m1, families, per_seed, omit, (off['F'], off['E']))
    agg = {}
    for t in totals:
        g = agg.setdefault(f"{t['set']}/{t['family']}/{t['partition']}", {}).setdefault(t['arm'], Counter())
        for k in ('used_km', 'allowed_km', 'off_power_km', 'bridges', 'bridge_km', 'shortlisted_paths', 'paths',
                  'over_budget_paths'):
            g[k] += t[k]
        g['empty'] += int(t['empty'])
    ref_km = {}
    for r in tables:
        for a in ARMS:
            if r[f'in_{a}'] and r.get('reference') is not None:
                g = cs.reference_group(r['reference'])
                key = f"{r['set']}/{r['family']}/{a}"
                ref_km.setdefault(key, Counter())[g] += r['length_m'] / 1000
    return {'gate': result, 'spans_by_arm': by_arm, 'omit': omit, 'off_power_km': off,
            'totals_by_group': {k: {a: dict(v) for a, v in g.items()} for k, g in agg.items()},
            'shortlist_km_by_reference': {k: dict(v) for k, v in ref_km.items()},
            'note': 'F-skip and D are reported and cannot meet the gate. Sums are over seeds 0-4.'}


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
