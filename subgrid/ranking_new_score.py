"""Stage 3 of the new-area ranking test: score F, F-skip, E and D once. See tasks/Ranking-New-Areas.md (revision 1).

Commands (run from the repository root, each into a new directory)
  reproduce --out DIR               F's code on development maps. On the seed-0 inner maps of A0 (B paths), the chain
                                    arm C at eps 0 and U, arm F must give the released flags (Stage 2, the chain
                                    screen and the shared-corridor run), and every arm must have F's candidates.
                                    No new-area map is opened, and no development E, F-skip or D shortlist is counted.
  freeze --reproduce DIR --out DIR  refuses uncommitted code or protocol, changed scoring code and a failed
                                    reproduction. Hashes the code, the scoring modules, the protocol, every input,
                                    the ten new-area maps and the eligible spans (saved as spans.json).
  score --freeze DIR --out DIR      once. Claims the freeze's marker with an exclusive create, repeats the
                                    development check, then scores every arm on N1-N3. Saves raw per-span flags,
                                    area totals and path tables (raw.json) before any summary, then the summary and
                                    the verdict (D4).
  audit-sample --score DIR --out DIR
                                    D5, only after the user approves the audit. The blinded sample: 30 off-power
                                    paths shortlisted by E and not F, and 30 by F and not E, on the same map.

Map sets on the 8 new areas, seeds 0-4:
  N1  A0 final fit, B paths (the frozen search)            guardrail
  N2  the same A0 maps, C paths at eps 0 (chain NFA < 0)   primary
  N3  U final fit, B paths                                 primary
The arms, budget (0.5572 km per valid km^2), 40 m scoring and tolerances are budget_ranking's, unchanged.

D4. G = (sum E - sum F) / sum F over N2 and N3, all areas and seeds, from the 40 m primary flags. A paired area
bootstrap resamples the 8 areas with replacement, 10,000 times (seed 20261230), and recomputes G from the resampled
areas' sums; the 95% interval is the 2.5 and 97.5 percentiles (numpy's linear method). A replicate whose sum F is 0
has no G; it is left out of the percentiles and counted. Guardrails, point estimates: G on N1 >= -0.03, and off-power
km of E over F, pooled over N1-N3, <= 1.10. Verdicts are taken in the protocol's table order, without the guardrails;
a guardrail failure is reported with that verdict, and improvement is then not established.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.geometry
import shapely.ops

from subgrid import budget_ranking as br
from subgrid import chain_significance as cs
from subgrid import jepa_compare as jc
from subgrid import jepa_wp0 as w0
from subgrid import moss_las_eval as las
from subgrid import ranking_new_areas as rn
from subgrid.corridor_data import TO_LL, commit, load, now, save, sha

ROOT = jc.ROOT
PROTOCOL = rn.PROTOCOL
RUN = rn.RUN
FITS = RUN / 'fits'
FITS_SHA256 = 'e2f2a2c0397d20961d868b729dde678b5f5f5e6d54126d188a6469e31887dd01'
COHORT_SHA256 = 'b5dbc17825bcd72fa7a0fef5ac93084c327bca7004d5548db18660eb6404d4a1'
AREAS = ('new_03', 'new_04', 'new_05', 'new_06', 'new_07', 'new_08', 'new_09', 'new_10')
SEEDS = (0, 1, 2, 3, 4)
SETS = {'N1': ('A0', 'N1_A0', 'B'), 'N2': ('C', 'N1_A0', 'C'), 'N3': ('U', 'N3_U', 'B')}
PRIMARY, GUARD = ('N2', 'N3'), 'N1'
DELTA, N1_FLOOR, OFF_RATIO = 0.05, -0.03, 1.10
BOOT, SEED, LEVEL = 10000, 20261230, 0.95
AUDIT_N, OFF_SHARE = 30, 0.5
ARMS = tuple(br.ARMS)
FLAGS = br.FLAGS
MARKER = 'SCORE_MARKER'
CODE = ('subgrid/ranking_new_score.py', 'tests/test_ranking_new_score.py')
# The scoring code is budget_ranking's and chain_significance's as frozen for their screens. Every other subgrid
# module must be unchanged since the budget-ranking freeze commit, apart from the new-area modules themselves.
REUSED_SHA256 = {
    'subgrid/budget_ranking.py': '630ac14d57ccb45fd98eddbad4c97c6f73da5127f35b15aa64569204b4040b53',
    'subgrid/chain_significance.py': 'c2d6af8a3cb9eb1cbf3ca80c9c3d29ba709aecb525e28ea298d927cc88c2d2f7',
}
BUDGET_FREEZE_COMMIT = '4bb88c8a708dea135087dc2ec61dff28550ea4f6'
NEW_MODULES = ('subgrid/ranking_new_areas.py', 'subgrid/ranking_new_score.py')
DEPENDENCIES = ('subgrid/jepa_compare.py', 'subgrid/linear_v4.py', 'subgrid/linear_v5.py',
                'subgrid/linked_corridors.py', 'subgrid/moss_las_eval.py', 'subgrid/jepa_wp0.py',
                'subgrid/jepa_stage0.py', 'subgrid/corridor_data.py', 'subgrid/ranking_new_areas.py')
VERDICTS = ('Established worthwhile improvement', 'Success', 'Improvement below the margin', 'Inconclusive',
            'Fell short')


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- pure pieces (tested on synthetic data) ----------

def relative_gain(e, f):
    return (e - f) / f if f else None


def bootstrap(e_by_area, f_by_area, reps=BOOT, seed=SEED):
    """Paired area bootstrap of G. Replicates with sum F = 0 have no G: left out and counted."""
    e, f = np.asarray(e_by_area, float), np.asarray(f_by_area, float)
    require(len(e) == len(f) > 0, 'bootstrap needs paired areas')
    idx = np.random.default_rng(seed).integers(0, len(e), size=(reps, len(e)))
    se, sf = e[idx].sum(1), f[idx].sum(1)
    ok = sf > 0
    g = (se[ok] - sf[ok]) / sf[ok]
    tail = 100 * (1 - LEVEL) / 2
    lo, hi = np.percentile(g, [tail, 100 - tail]) if len(g) else (np.nan, np.nan)
    return {'lower': float(lo), 'upper': float(hi), 'replicates': reps, 'zero_F_replicates': int((~ok).sum()),
            'seed': seed, 'level': LEVEL}


def leave_one_out(e_by_area, f_by_area, areas):
    e, f = sum(e_by_area), sum(f_by_area)
    return {a: relative_gain(e - ea, f - fa) for a, ea, fa in zip(areas, e_by_area, f_by_area)}


def verdict(g, lo, hi, n1, off_ratio):
    """D4, in the protocol's table order; the guardrails do not change the verdict, only whether it establishes
    improvement."""
    guard = {'n1': n1 is not None and n1 >= N1_FLOOR,
             'off_power': off_ratio is not None and off_ratio <= OFF_RATIO + 1e-12}
    if g is None or not np.isfinite(lo) or not np.isfinite(hi):
        v = 'Undefined'
    elif lo >= DELTA:
        v = VERDICTS[0]
    elif g >= DELTA and lo > 0:
        v = VERDICTS[1]
    elif lo > 0:
        v = VERDICTS[2]
    elif hi >= DELTA:
        v = VERDICTS[3]
    else:
        v = VERDICTS[4]
    met = all(guard.values())
    return {'verdict': v, 'guardrails': guard, 'guardrails_met': met,
            'E_worse_than_F': v == VERDICTS[4] and hi < 0,
            'improvement_established': v in VERDICTS[:2] and met,
            'E_becomes_default': v in VERDICTS[:2] and met,
            'G': g, 'lower': lo, 'upper': hi, 'delta': DELTA, 'N1_G': n1, 'N1_floor': N1_FLOOR,
            'off_power_ratio': off_ratio, 'off_power_ratio_max': OFF_RATIO}


def summarise(flags, totals, tables, areas=AREAS):
    """flags: one row per set, seed, area, span and arm; totals: one per set, seed, area and arm; tables: path rows."""
    count = Counter()
    for f in flags:
        for k in FLAGS:
            count[f['set'], f['arm'], f['area'], k] += f[k]
            count[f['set'], f['arm'], f['seed'], 'seed', k] += f[k]
            count[f['set'], f['arm'], f['stratum'], 'stratum', k] += f[k]

    def by_area(sets, arm, k='primary'):
        return [sum(count[s, arm, a, k] for s in sets) for a in areas]

    e, f = by_area(PRIMARY, 'E'), by_area(PRIMARY, 'F')
    g = relative_gain(sum(e), sum(f))
    boot = bootstrap(e, f)
    n1 = relative_gain(sum(by_area([GUARD], 'E')), sum(by_area([GUARD], 'F')))
    off = {a: sum(t['off_power_km'] for t in totals if t['arm'] == a) for a in ARMS}
    ratio = off['E'] / off['F'] if off['F'] else None
    result = verdict(g, boot['lower'], boot['upper'], n1, ratio)
    sets = sorted({f['set'] for f in flags})
    per_set = {}
    for s in sets:
        es, fs = by_area([s], 'E'), by_area([s], 'F')
        per_set[s] = {
            'G': relative_gain(sum(es), sum(fs)), 'leave_one_area_out': leave_one_out(es, fs, areas),
            'counts': {a: {k: sum(by_area([s], a, k)) for k in FLAGS} for a in ARMS},
            'by_area': {a: {k: dict(zip(areas, by_area([s], a, k))) for k in FLAGS} for a in ARMS},
            'by_seed_primary': {a: [count[s, a, n, 'seed', 'primary'] for n in SEEDS] for a in ARMS},
            'by_stratum_primary': {a: {st: count[s, a, st, 'stratum', 'primary'] for st in ('long', 'short')}
                                   for a in ARMS}}
    agg = {}
    for t in totals:
        gr = agg.setdefault(t['set'], {}).setdefault(t['arm'], Counter())
        for k in ('used_km', 'allowed_km', 'off_power_km', 'bridges', 'bridge_km', 'shortlisted_paths', 'paths',
                  'over_budget_paths'):
            gr[k] += t[k]
        gr['empty'] += int(t['empty'])
    ref_km = {}
    for r in tables:
        for a in ARMS:
            if r[f'in_{a}'] and r.get('reference') is not None:
                key = f"{r['set']}/{a}"
                ref_km.setdefault(key, Counter())[cs.reference_group(r['reference'])] += r['length_m'] / 1000
    combined = {}
    if GUARD in sets:
        base = sum(by_area([GUARD], 'F'))
        for s in PRIMARY:
            if s in sets:
                got = sum(by_area([s], 'E'))
                combined[f'{s}+E vs {GUARD}+F'] = {'E': got, 'F': base, 'relative': relative_gain(got, base)}
    return {'verdict': result, 'bootstrap': boot, 'primary_by_area': {'E': dict(zip(areas, e)), 'F': dict(zip(areas, f))},
            'leave_one_area_out_pooled': leave_one_out(e, f, areas), 'by_set': per_set, 'off_power_km': off,
            'totals_by_set': {s: {a: dict(v) for a, v in g_.items()} for s, g_ in agg.items()},
            'shortlist_km_by_reference': {k: dict(v) for k, v in ref_km.items()},
            'combined_pipelines_descriptive': combined,
            'note': 'Sums over seeds 0-4 and the 8 new areas. Only E against F on N2 and N3 decides; F-skip, D, the '
                    '60 m and unbridged flags, the per-set values and the combined pipelines are descriptive.'}


def audit_pools(paths):
    """Off-power paths shortlisted by exactly one of E and F on the same map. A geometry found in both pools is
    dropped from both; within a pool, repeats of a geometry keep the first."""
    pools, where = {'E_only': [], 'F_only': []}, {}
    for r in paths:
        if r['in_E'] == r['in_F'] or r['off_power_m'] < OFF_SHARE * r['length_m']:
            continue
        name = 'E_only' if r['in_E'] else 'F_only'
        where.setdefault(r['wkt'], set()).add(name)
        pools[name].append(r)
    out = {}
    for name, rows in pools.items():
        seen, keep = set(), []
        for r in rows:
            if len(where[r['wkt']]) == 1 and r['wkt'] not in seen:
                seen.add(r['wkt'])
                keep.append(r)
        out[name] = keep
    return out


def audit_sample(paths, n=AUDIT_N, seed=SEED):
    """Up to n paths from each pool, drawn without replacement, then shuffled together and given blinded ids."""
    pools = audit_pools(paths)
    rng = np.random.default_rng(seed)
    picked = []
    for name in ('E_only', 'F_only'):
        rows = pools[name]
        k = min(n, len(rows))
        idx = sorted(rng.choice(len(rows), size=k, replace=False).tolist()) if k else []
        picked += [(name, rows[i]) for i in idx]
    sample, key = [], {}
    for j, i in enumerate(rng.permutation(len(picked)), 1):
        name, r = picked[int(i)]
        aid = f'A{j:02d}'
        sample.append({'audit_id': aid, 'area': r['area'], 'wkt': r['wkt']})
        key[aid] = {'pool': name, 'set': r['set'], 'map': r['map'], 'area': r['area'], 'path': r['path']}
    return sample, key, {k: len(v) for k, v in pools.items()}


def new_maps():
    """(set, family, label, seed, fit name, path kind) for every new-area map scored."""
    return [(s, fam, f"{fam if fam != 'C' else 'A0'}_s{seed}", seed, name, kind)
            for seed in SEEDS for s, (fam, name, kind) in SETS.items()]


# ---------- inputs ----------

class NewInputs:
    """Pinned Stage 1 and Stage 2 records and per-area context for the 8 new areas, as jepa_stage0.area_inputs builds
    it for development areas: cache validity and finite MOSS road probability, the MOSS max raster, OSM power."""

    def __init__(self, with_las=True):
        self.digests = {}
        self.check(RUN / 'stage1.json', rn.STAGE1_SHA256)
        self.check(FITS / 'fits.json', FITS_SHA256)
        self.check(rn.NEW / 'cohort.json', COHORT_SHA256)
        s1, self.fits = load(RUN / 'stage1.json'), load(FITS / 'fits.json')
        require(self.fits['cohort_sha256'] == COHORT_SHA256 == s1['cohort_sha256'], 'Cohort differs between stages')
        self.check(rn.MOSS / 'aois.json', s1['moss_registry_sha256'])
        rel = f'{cs.STAGE2}/stage/protocol.json'
        self.search = load(self.check(ROOT / rel, cs.PINNED[rel]))['search']
        require(tuple(s1['kept']) == AREAS and not s1['dropped'], 'Stage 1 kept other areas')
        reg = {a['aoi_id']: a for a in load(rn.MOSS / 'aois.json')['aois']}
        rows = {r['aoi_id']: r for r in s1['areas']}
        self.context, self.span_lists, self.las_items = {}, {}, {}
        for aid in AREAS:
            a, row = reg[aid], rows[aid]
            for f, h in s1['inputs'].items():
                if f"/{aid}/" in f or f.endswith(f'/{aid}.npz'):
                    self.check(ROOT / f, h)
            t = np.array(a['transform'])
            require(a['crs'] == 'EPSG:3301' and t[1] == t[3] == 0, f'Unexpected grid: {aid}')
            with np.load(rn.NEW / 'cache' / f'{aid}.npz') as z:
                valid = z['valid']
                require(np.allclose(z['transform'], t, rtol=0, atol=1e-6), f'Cache transform: {aid}')
            d = rn.MOSS / 'work' / aid
            for f, h in row['moss']['outputs'].items():
                self.check(d / f, h)
            with rasterio.open(d / 'moss_p10_max.tif') as src:
                require(src.crs.to_epsg() == 3301 and src.shape == valid.shape == tuple(a['shape'])
                        and np.allclose(tuple(src.transform)[:6], t, rtol=0, atol=1e-6), f'Road grid: {aid}')
                road = src.read(1)
            item = {'valid': valid & np.isfinite(road), 'transform': t, 'maps': {'MOSS_max': road}}
            power, hv = jc.osm_lines(a)
            km2 = float(item['valid'].sum()) * abs(t[0] * t[4]) / 1e6
            self.context[aid] = (item, power, hv, km2)
            wv, _ = w0.valid_mask(a)
            spans = w0.eligible_spans(a, w0.osm(a), wv)
            require(len(spans) == row['eligible_spans'], f'Eligible spans differ from Stage 1: {aid}')
            self.span_lists[aid] = spans
            if with_las:
                self.check(rn.NEW / 'labels' / f'{aid}_reference_epsg3301.geojson')
                self.las_items[aid] = las_item(a)

    def check(self, path, expected=None):
        d = sha(path)
        require(expected is None or d == expected, f'Input changed: {path}')
        self.digests[str(Path(path).resolve().relative_to(ROOT))] = d
        return path

    def map_file(self, name, seed):
        f = f'{name}_s{seed}.npz'
        return self.check(FITS / f, self.fits['maps_sha256'][f])

    def spans(self, aid):
        return self.span_lists[aid]


def las_item(a):
    """moss_las_eval.load_item for a new area: its labels folder and its own MOSS outputs."""
    old = las.MOSS
    las.MOSS = rn.MOSS / 'work'
    try:
        return las.load_item(dict(a, labels=str(rn.NEW / 'labels')))
    finally:
        las.MOSS = old


def spans_doc(inp):
    return {aid: inp.spans(aid) for aid in AREAS}


# ---------- the development check ----------

def dev_check():
    """F on one development map per map type (seed 0, inner): A0 with B paths, C at eps 0, U. Returns spans checked
    and F's counts; no other arm's shortlist is counted."""
    binp = br.Inputs()
    ref = br.released_flags()
    checked, counts = Counter(), Counter()
    for set_, fam, label, part, areas, open_map, kind in br.maps(binp):
        if part != 'inner_val' or label not in ('A0_s0', 'U_s0') or fam == 'S':
            continue
        with np.load(open_map()) as z:
            for aid in areas:
                item, power, hv, km2 = binp.context[aid]
                spans = binp.spans(aid)
                if not spans:
                    continue
                pieces, linked = br.paths_for(kind, z[aid], item, binp.search)
                res, _ = br.score_map(item, z[aid], pieces, linked, spans, power, km2, binp.search)
                for arm in ARMS:
                    require(res[arm]['all'] == res['F']['all'], f'Candidates differ for {arm}: {fam} {aid}')
                for j, span in enumerate(spans):
                    pair, f = binp.pair(span), res['F']
                    if set_ == 'M1':
                        r = binp.released[label, part, aid, pair]
                        expect, got = (int(r['all']), int(r['primary_stop'])), (int(f['all'][j]), int(f['primary'][j]))
                    else:
                        expect, got = ref[set_, label, part, aid, pair], tuple(int(f[k][j]) for k in FLAGS)
                    require(got == expect, f'F differs from the released flags: {fam} {label} {aid} {pair}')
                    checked[fam] += 1
                    counts[f'{fam}/all'] += f['all'][j]
                    counts[f'{fam}/primary'] += f['primary'][j]
        print('development check', fam, label, 'inner_val', 'reproduced', flush=True)
    require(set(checked) == {'A0', 'C', 'U'}, f'Development check covered {sorted(checked)}')
    return dict(checked), {k: int(v) for k, v in counts.items()}, binp.digests


def reproduce(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    checked, counts, digests = dev_check()
    out.mkdir(parents=True)
    save(out / 'reproduce.json', {'created_utc': now(), 'source_commit': commit(),
                                  'code_sha256': {c: sha(ROOT / c) for c in CODE},
                                  'protocol_sha256': sha(ROOT / PROTOCOL), 'inputs_sha256': digests,
                                  'spans_checked': checked, 'F_counts': counts, 'reproduced': True,
                                  'note': 'F equals the released flags on the seed-0 inner maps of A0, C at eps 0 and '
                                          'U, and every arm has F\'s candidates. No new-area map was opened.'})
    print('reproduced', checked)


# ---------- freeze and score ----------

def uncommitted():
    r = subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests', PROTOCOL], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def changed_modules():
    """subgrid modules changed since the budget-ranking freeze, other than the new-area modules."""
    r = subprocess.run(['git', 'diff', '--name-only', BUDGET_FREEZE_COMMIT, 'HEAD', '--', 'subgrid'], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return sorted(set(r.stdout.split()) - set(NEW_MODULES))


def code_hashes():
    return {c: sha(ROOT / c) for c in (*CODE, *REUSED_SHA256, *DEPENDENCIES)}


def freeze(rep, out):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = uncommitted()
    require(not dirty, f'Commit the code and protocol before freezing:\n{dirty}')
    require(not changed_modules(), f'Modules changed since the budget-ranking freeze: {changed_modules()}')
    for c, h in REUSED_SHA256.items():
        require(sha(ROOT / c) == h, f'{c} differs from its frozen version')
    record = load(rep / 'reproduce.json')
    require(record.get('reproduced') is True and record['code_sha256'] == {c: sha(ROOT / c) for c in CODE},
            'The development check did not reproduce, or the code changed since')
    inp = NewInputs()
    check_maps(inp)
    out.mkdir(parents=True)
    save(out / 'spans.json', spans_doc(inp))
    save(out / 'freeze.json', {
        'created_utc': now(), 'source_commit': commit(), 'code_sha256': code_hashes(),
        'protocol_sha256': sha(ROOT / PROTOCOL),
        'protocol_approved_revision_sha256': rn.APPROVED_PROTOCOL_SHA256,
        'protocol_note': 'The approved revision plus the Stage 0-2 records and the Stage 0 correction note.',
        'reproduce_sha256': sha(rep / 'reproduce.json'), 'reproduce_dir': str(rep.resolve()),
        'development_inputs_sha256': record['inputs_sha256'], 'inputs_sha256': inp.digests,
        'spans_sha256': sha(out / 'spans.json'), 'search': inp.search, 'areas': list(AREAS),
        'sets': {s: list(v) for s, v in SETS.items()}, 'arms': {a: list(v) for a, v in br.ARMS.items()},
        'statistic': {'primary_sets': list(PRIMARY), 'guardrail_set': GUARD, 'delta': DELTA, 'n1_floor': N1_FLOOR,
                      'off_power_ratio_max': OFF_RATIO, 'bootstrap_replicates': BOOT, 'seed': SEED, 'level': LEVEL},
        'audit': {'per_pool': AUDIT_N, 'off_power_share_min': OFF_SHARE, 'seed': SEED}})
    print('frozen', out / 'freeze.json')


def score_new(inp):
    flags, totals, tables = [], [], []
    tol = inp.search['tolerance_m']
    for set_, fam, label, seed, name, kind in new_maps():
        with np.load(inp.map_file(name, seed)) as z:
            for aid in AREAS:
                item, power, hv, km2 = inp.context[aid]
                spans, p = inp.spans(aid), z[aid]
                require(rn.finite_matches_valid(p, item['valid']), f'Finite map cells differ from valid: {label} {aid}')
                pieces, linked = br.paths_for(kind, p, item, inp.search)
                res, table = br.score_map(item, p, pieces, linked, spans, power, km2, inp.search, inp.las_items[aid])
                for arm in ARMS:
                    require(res[arm]['all'] == res['F']['all'], f'Candidates differ for {arm}: {set_} {label} {aid}')
                for j, span in enumerate(spans):
                    for arm in ARMS:
                        flags.append({'set': set_, 'family': fam, 'map': label, 'seed': seed, 'area': aid,
                                      'pair': cs.Inputs.pair(span), 'way': span['way'], 'stratum': span['stratum'],
                                      'arm': arm, **{k: int(res[arm][k][j]) for k in FLAGS}})
                for arm in ARMS:
                    totals.append({'set': set_, 'family': fam, 'map': label, 'seed': seed, 'area': aid, 'arm': arm,
                                   **{k: v for k, v in res[arm].items() if k not in FLAGS}})
                near = power.buffer(tol) if power is not None else None
                for r in table:
                    ln = linked[r['path']][0]
                    if any(r[f'in_{a}'] for a in ARMS):
                        r['off_power_m'] = float((ln.difference(near) if near is not None else ln).length)
                        r['wkt'] = shapely.to_wkt(ln, rounding_precision=2)
                    tables.append(dict(r, set=set_, family=fam, map=label, seed=seed, area=aid))
        print(set_, label, 'scored', flush=True)
    return flags, totals, tables


def check_maps(inp):
    for name in ('N1_A0', 'N3_U'):
        for seed in SEEDS:
            with np.load(inp.map_file(name, seed)) as z:
                require(sorted(z.files) == list(AREAS), f'Wrong areas in {name}_s{seed}')


def same_json(a, b):
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def score(frz, out):
    rec = load(frz / 'freeze.json')
    require(rec['code_sha256'] == code_hashes(), 'Code changed since the freeze')
    require(not out.exists(), f'Choose a new directory: {out}')
    br.claim(frz / MARKER, f'score started {now()} from freeze {sha(frz / "freeze.json")}\n')
    checked, counts, digests = dev_check()
    require(digests == rec['development_inputs_sha256'], 'Development inputs changed since the freeze')
    inp = NewInputs()
    check_maps(inp)
    require(inp.digests == rec['inputs_sha256'], 'Inputs changed since the freeze')
    require(sha(frz / 'spans.json') == rec['spans_sha256'] and same_json(spans_doc(inp), load(frz / 'spans.json')),
            'Eligible spans changed since the freeze')
    out.mkdir(parents=True)
    flags, totals, tables = score_new(inp)
    save(out / 'raw.json', {'note': 'raw per-span flags, area totals and path tables, saved before any summary',
                            'development_check': {'spans_checked': checked, 'F_counts': counts},
                            'flags': flags, 'totals': totals, 'paths': tables})
    summary = summarise(flags, totals, tables)
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(),
                                'freeze_sha256': sha(frz / 'freeze.json'), 'raw_sha256': sha(out / 'raw.json'),
                                **summary})
    save(out / 'result.json', {'freeze_sha256': sha(frz / 'freeze.json'),
                               'outputs_sha256': {f: sha(out / f) for f in ('raw.json', 'summary.json')},
                               'verdict': summary['verdict']})
    print('verdict', summary['verdict'])


def audit(score_dir, out):
    res = load(score_dir / 'result.json')
    require(sha(score_dir / 'raw.json') == res['outputs_sha256']['raw.json'], 'raw.json changed since scoring')
    require(not out.exists(), f'Choose a new directory: {out}')
    sample, key, pools = audit_sample(load(score_dir / 'raw.json')['paths'])
    out.mkdir(parents=True)
    feats = []
    with (out / 'sample.csv').open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['audit_id', 'area', 'centre_lon', 'centre_lat', 'mark', 'note'])
        for s in sample:
            g = shapely.ops.transform(TO_LL, shapely.from_wkt(s['wkt']))
            c = g.interpolate(0.5, normalized=True)
            w.writerow([s['audit_id'], s['area'], f'{c.x:.6f}', f'{c.y:.6f}', '', ''])
            feats.append({'type': 'Feature', 'geometry': shapely.geometry.mapping(g),
                          'properties': {'audit_id': s['audit_id'], 'area': s['area']}})
    save(out / 'sample.geojson', {'type': 'FeatureCollection', 'features': feats})
    save(out / 'key.json', {'note': 'Do not open before marking sample.csv.', 'key': key})
    save(out / 'audit.json', {'created_utc': now(), 'source_commit': commit(), 'score_result_sha256':
                              sha(score_dir / 'result.json'), 'raw_sha256': res['outputs_sha256']['raw.json'],
                              'pool_sizes': pools, 'sampled': len(sample), 'per_pool': AUDIT_N,
                              'off_power_share_min': OFF_SHARE, 'seed': SEED,
                              'marks': ['power', 'other linear feature', 'none', 'unsure'],
                              'files_sha256': {f: sha(out / f) for f in ('sample.csv', 'sample.geojson', 'key.json')}})
    print('audit sample', len(sample), 'pools', pools)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('reproduce').add_argument('--out', type=Path, required=True)
    for name, src in (('freeze', 'reproduce'), ('score', 'freeze'), ('audit-sample', 'score')):
        f = sub.add_parser(name)
        f.add_argument(f'--{src}', type=Path, required=True)
        f.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'reproduce':
        reproduce(args.out)
    elif args.cmd == 'freeze':
        freeze(args.reproduce, args.out)
    elif args.cmd == 'score':
        score(args.freeze, args.out)
    else:
        audit(args.score, args.out)


if __name__ == '__main__':
    main()
