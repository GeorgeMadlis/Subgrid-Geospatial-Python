"""New areas for testing the evidence ranking. See tasks/Ranking-New-Areas.md (revision 1).

Commands (run from the repository root)
  precheck --out DIR    Stage 0. Windows that pass D1 and D2 from the 2026-12-08 line snapshot, the earlier AOI boxes
                        and WorldCover only. No imagery is read. Writes precheck.json with every qualifying window in
                        the seeded order, the greedy spaced selection (at most 8) and, for each selected window, its
                        lines, distance to the nearest used area and the earlier areas that share its lines.
  cohort                Stage 1. The approved selection as new/cohort.json (ids new_01 ... new_08).
  acquire | prepare [--aid ID] | labels
                        Stage 1. The v7 fresh-area pipeline (power_hv_data, unchanged, with the scene-coverage
                        fallback) pointed at runs/ranking-new-areas-20261230/new: Sentinel-2 2020-2025, WorldCover,
                        OSM power and transport, ETAK and OSM linear references; P_v4 feature caches; v4 LAS labels.
  moss-registry         Stage 1. moss/aois.json: the new areas' 10 m grids, for moss_las_run on the Mac mini.
  replace-border --precheck DIR
                        Stage 1 correction. The first cohort held two windows outside Estonia (no border test at
                        Stage 0). Keeps the cohort areas that the border-tested pre-check in DIR also selects, adds
                        its other windows as new_09, new_10, ..., keeps the first cohort, MOSS registry and label
                        summary as *_original.json, and writes cohort_replacements.json for acquisition.
  acquire | labels --replacements
                        Stage 1. As above, for the replacement areas only.
  fit                   Stage 2. A0 (16 training areas) and U (plus the 7 U pool areas) final fits, seeds 0-4, with
                        the shared-corridor code's sampling and model. Each fit's inner maps are compared with the
                        archived ones (seed 0 must be bit-identical; seeds 1-4 are recorded) before any new area is
                        predicted. Writes fits/N1_A0_s<seed>.npz and fits/N3_U_s<seed>.npz for the 8 new areas, all
                        hashed. No map is scored.
  check                 Stage 1. Valid fraction, cell counts, eligible spans, MOSS completeness and label counts per
                        area, and the drop rule. Nothing is extracted, ranked or scored.

D1: windows 10 x 10 km centred every 2 km along OSM lines >= 110 kV, >= 6 km of >= 35 kV line inside, WorldCover tree
0.25-0.85, water < 0.10, valid > 0.98; >= 10 km from every used area and from each other; no >= 110 kV way sharing a
way ID, normalised name or end node (<= 1 m) with any >= 35 kV way of a fit area (the 16 WP0 training areas and the
7 U pool areas); and lie >= 99% inside Estonia's OSM national boundary (relation 79510, 30 December 2026 snapshot;
the boundary includes territorial waters). The border test was added after Stage 0 and is applied to the candidates in
the seeded order, so the order of the other candidates is unchanged. D2: 8 windows, greedy in a shuffled order with seed 20261230; at least 6, or stop.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box

from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.linear_v4_data import ROOT
from subgrid.power_hv_data import LINES, SIZE, norm

PROTOCOL = 'tasks/Ranking-New-Areas.md'
APPROVED_PROTOCOL_SHA256 = 'da91bbe26601d59cbc8c289eb1a545df1be82e0d31bc756398f1bd60322dfecb'
V6, V7 = 'runs/power-hv-20261221/fresh', 'runs/power-hv-20261222/fresh'
USED = ['runs/moss-las/aois.json', 'runs/corridor-v3/cohort.json', 'runs/corridor-v3/cohort-dev29.json',
        'runs/linear-v5/cohort-test.json', f'{V6}/cohort_original.json', f'{V6}/cohort.json', f'{V7}/cohort.json']
WP0 = 'runs/jepa-wp0-20261225/split_manifest.json'
POOL_U = ['fresh_hv_02', 'fresh_hv_03', 'fresh_hv_07', 'fresh_hv_08', 'fresh_v7_03', 'fresh_v7_05', 'test_v5_01']
SEED = 20261230
N, N_MIN = 8, 6
MIN_DISTANCE_M = 10000.0
MIN_LINE_M = 6000.0
STEP_M = 2000.0
WC = {'tree': (0.25, 0.85), 'max_water': 0.10, 'min_valid': 0.98}
CODE = ('subgrid/ranking_new_areas.py', 'tests/test_ranking_new_areas.py')
RUN = ROOT / 'runs' / 'ranking-new-areas-20261230'
NEW = RUN / 'new'
MOSS = RUN / 'moss'
ETAK_DIR = ROOT / 'data' / 'raw' / 'etak-linear-new-20261230'
OSM_DIR = ROOT / 'data' / 'raw' / 'osm-linear-new-20261230'
SPLIT = 'new_rank'
MOSS_CHECKPOINT_SHA256 = '9554c8abe4c6fd8078c08218bb97b5feb38f31070052505cc8fce1899d381f34'
MIN_VALID = 0.98
ESTONIA = ROOT / 'data' / 'raw' / 'osm-estonia-boundary-20261230' / 'boundary.json'
MIN_INSIDE = 0.99
FIRST_NEW_ID = 9
SHARED = 'runs/shared-corridor-training-20261230'
SHARED_FITS_SHA256 = 'fe80dec6da18a014d8b9131e663d293abb744b57368ac4740fc7ab3f14831963'
STAGE1_SHA256 = 'bedd8e7d76b56af3abb9fc35b046c8c8d7343ce148c4ae9dab93c0a3b03d2759'
SEEDS = (0, 1, 2, 3, 4)
FIT_ARMS = {'N1_A0': 'A0', 'N3_U': 'U'}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- pure pieces (tested on synthetic lines) ----------

class LineIndex:
    """The >= 35 kV ways that intersect a set of boxes, by way ID, normalised name and end node."""

    def __init__(self, lines, tree, boxes):
        self.lines = lines
        self.idx = sorted({int(i) for b in boxes for i in tree.query(b, predicate='intersects')})
        self.ids = {lines[i]['id'] for i in self.idx}
        self.names = {norm(lines[i]['name']) for i in self.idx if lines[i]['name']}
        ends = [c for i in self.idx for c in (lines[i]['geom'].coords[0], lines[i]['geom'].coords[-1])]
        self.end_tree = shapely.STRtree(shapely.points(np.array(ends))) if ends else None

    def match(self, line):
        """Why a line is linked to these boxes, or None."""
        if line['id'] in self.ids:
            return 'way_id'
        if line['name'] and norm(line['name']) in self.names:
            return 'name'
        if self.end_tree is not None:
            e = shapely.points([line['geom'].coords[0], line['geom'].coords[-1]])
            if len(self.end_tree.query(e, predicate='dwithin', distance=1.0)[0]):
                return 'end_node'
        return None


def excluded(g, lines, tree, fit_index):
    """D1: the first >= 110 kV way in the window that is linked to a fit area, as (reason, way ID), or None."""
    for i in tree.query(g, predicate='intersects'):
        line = lines[i]
        if line['kv'] < 110:
            continue
        why = fit_index.match(line)
        if why:
            return why, line['id']
    return None


def estonia():
    """Estonia's national boundary (outer rings of the OSM relation) in EPSG:3301."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union
    from subgrid.corridor_data import TO_M
    rel = load(ESTONIA)['elements']
    require(len(rel) == 1 and rel[0]['id'] == 79510, 'Expected the single Estonia relation 79510')
    rings = [LineString([TO_M(p['lon'], p['lat']) for p in m['geometry']]) for m in rel[0]['members']
             if m['type'] == 'way' and m['role'] == 'outer']
    return unary_union(list(polygonize(unary_union(rings))))


def inside_fraction(bounds, country):
    g = box(*bounds)
    return round(g.intersection(country).area / g.area, 4)


def wc_ok(wc):
    return (WC['tree'][0] <= wc['tree_fraction'] <= WC['tree'][1] and wc['water_fraction'] < WC['max_water']
            and wc['valid_fraction'] > WC['min_valid'])


def greedy(cands, wc_of, n=N):
    """Take windows in order if >= 10 km from those already taken and passing WorldCover. Returns (chosen, checked)."""
    chosen, boxes, checked = [], [], 0
    for c in cands:
        g = box(*c['bounds'])
        if any(g.distance(b) < MIN_DISTANCE_M for b in boxes):
            continue
        wc = wc_of(c['bounds'])
        checked += 1
        if wc is None or not wc_ok(wc):
            continue
        chosen.append(dict(c, **wc))
        boxes.append(g)
        if len(chosen) == n:
            break
    return chosen, checked


# ---------- Stage 0 ----------

def used_areas():
    out = {}
    for f in USED:
        for e in load(ROOT / f)['aois']:
            out.setdefault(e['aoi_id'], box(*e['bounds']))
    return out


def fit_boxes(used):
    m = load(ROOT / WP0)
    train = sorted(a for a, p in m['partition_of_area'].items() if p == 'train')
    require(len(train) == 16, 'Expected 16 WP0 training areas')
    names = train + POOL_U
    require(all(a in used for a in names), 'A fit area is missing from the used registries')
    return names, [used[a] for a in names]


def precheck(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    from subgrid.corridor_v3_data import describe_window, lines_ge_kv, worldcover_stats
    lines = lines_ge_kv(LINES, min_kv=35.0)
    tree = shapely.STRtree([line['geom'] for line in lines])
    used = used_areas()
    fit_names, fit = fit_boxes(used)
    fit_index = LineIndex(lines, tree, fit)
    used_boxes = list(used.values())
    reasons, cands = {}, []
    for line in lines:
        if line['kv'] < 110:
            continue
        for d in np.arange(STEP_M / 2, line['geom'].length, STEP_M):
            p = line['geom'].interpolate(d)
            b = [round(p.x - SIZE / 2, 2), round(p.y - SIZE / 2, 2), round(p.x + SIZE / 2, 2), round(p.y + SIZE / 2, 2)]
            g = box(*b)
            if min(g.distance(u) for u in used_boxes) < MIN_DISTANCE_M:
                reasons['near_used_area'] = reasons.get('near_used_area', 0) + 1
                continue
            info = describe_window(b, lines, tree)
            if info['hv_length_m'] < MIN_LINE_M:
                reasons['short_line'] = reasons.get('short_line', 0) + 1
                continue
            why = excluded(g, lines, tree, fit_index)
            if why:
                reasons[why[0]] = reasons.get(why[0], 0) + 1
                continue
            cands.append({'bounds': b, 'cx': round(p.x, 1), 'cy': round(p.y, 1), 'centre_way': line['id'], **info})
    rng = np.random.default_rng(SEED)
    rng.shuffle(cands)
    country, inside = estonia(), []
    for c in cands:
        c['inside_estonia'] = inside_fraction(c['bounds'], country)
        if c['inside_estonia'] >= MIN_INSIDE:
            inside.append(c)
        else:
            reasons['outside_estonia'] = reasons.get('outside_estonia', 0) + 1
    cands = inside
    errors, seen = [], {}

    def wc_of(b):
        key = tuple(b)
        if key not in seen:
            try:
                seen[key] = worldcover_stats(b)
            except Exception as e:  # noqa: BLE001
                errors.append({'bounds': b, 'error': repr(e)[:200]})
                seen[key] = None
        return seen[key]

    chosen, checked = greedy(cands, wc_of)
    # Every spaced window passing WorldCover, for the capacity count (the selection takes the first N).
    capacity, _ = greedy(cands, wc_of, n=10 ** 6)
    per_used = {a: LineIndex(lines, tree, [g]) for a, g in used.items()}
    for i, c in enumerate(chosen, 1):
        g = box(*c['bounds'])
        hv = [lines[k] for k in tree.query(g, predicate='intersects') if lines[k]['kv'] >= 110]
        shares = {}
        for a, ix in per_used.items():
            hits = sorted({f'{ix.match(line)}:{line["id"]}' for line in hv if ix.match(line)})
            if hits:
                shares[a] = hits
        near = min(used.items(), key=lambda kv: g.distance(kv[1]))
        c.update({'window_id': f'new_{i:02d}', 'nearest_used_area': near[0],
                  'nearest_used_km': round(g.distance(near[1]) / 1000, 2), 'shares_lines_with': shares,
                  'hv_ways': sorted({line['id'] for line in hv}),
                  'hv_names': sorted({line['name'] for line in hv if line['name']}),
                  'kv': sorted({line['kv'] for line in hv})})
    out.mkdir(parents=True)
    save(out / 'precheck.json', {
        'created_utc': now(), 'source_commit': commit(), 'code_sha256': {c: sha(ROOT / c) for c in CODE},
        'protocol_sha256': sha(ROOT / PROTOCOL),
        'protocol_matches_approved_revision': sha(ROOT / PROTOCOL) == APPROVED_PROTOCOL_SHA256,
        'lines_sha256': sha(LINES), 'estonia_boundary_sha256': sha(ESTONIA), 'used_registries': {f: sha(ROOT / f) for f in USED}, 'wp0_sha256': sha(ROOT / WP0),
        'criteria': {'size_m': SIZE, 'step_m': STEP_M, 'min_distance_m': MIN_DISTANCE_M, 'min_line_m': MIN_LINE_M,
                     'worldcover': WC, 'seed': SEED, 'min_inside_estonia': MIN_INSIDE, 'n': N, 'n_min': N_MIN,
                     'exclusion': 'way ID, normalised name or end node (<= 1 m) of any >= 35 kV way intersecting a '
                                  'fit area', 'fit_areas': fit_names},
        'audit': {'used_areas': len(used), 'fit_ways': len(fit_index.ids), 'fit_names': len(fit_index.names),
                  'window_centres_rejected': reasons, 'qualifying_centres': len(cands),
                  'spaced_windows_passing_worldcover': len(capacity), 'worldcover_checked_for_selection': checked,
                  'worldcover_errors': errors},
        'enough': len(chosen) >= N_MIN, 'selection': chosen})
    print('qualifying centres', len(cands), 'rejected', reasons)
    print('spaced windows passing WorldCover', len(capacity), 'selected', len(chosen), 'errors', len(errors))
    for c in chosen:
        print(c['window_id'], c['kv'], c['hv_names'], c['hv_length_m'], round(c['tree_fraction'], 2),
              c['nearest_used_area'], c['nearest_used_km'], sorted(c['shares_lines_with']))


# ---------- Stage 1 ----------

def use_new():
    """Point the unchanged v6/v7 pipeline at the new areas, with the v7 scene-coverage fallback."""
    from subgrid import power_hv_data as phd
    phd.OUT, phd.AOIS, phd.CACHE = NEW, NEW / 'aois', NEW / 'cache'
    phd.LABELS, phd.PRED, phd.COHORT = NEW / 'labels', NEW / 'pred', NEW / 'cohort.json'
    phd.ETAK, phd.OSM, phd.SCENE_FALLBACK, phd.RULES = ETAK_DIR, OSM_DIR, True, ROOT / PROTOCOL
    return phd


def cohort_doc(pre):
    """The approved selection as a cohort in the v6/v7 format."""
    require(pre['enough'] and N_MIN <= len(pre['selection']) <= N, 'The pre-check did not meet D2')
    aois = [dict(c, aoi_id=c['window_id'], split=SPLIT) for c in pre['selection']]
    return {'created_utc': now(), 'source_commit': commit(), 'protocol_sha256': sha(ROOT / PROTOCOL),
            'precheck_sha256': sha(RUN / 'precheck' / 'precheck.json'),
            'approval': 'Selection approved by the user on 30 December 2026 (D7) before any acquisition.',
            'aois': aois}


def cohort(_):
    path = NEW / 'cohort.json'
    require(not path.exists(), f'{path} exists')
    NEW.mkdir(parents=True, exist_ok=True)
    doc = cohort_doc(load(RUN / 'precheck' / 'precheck.json'))
    save(path, doc)
    print('cohort', [e['aoi_id'] for e in doc['aois']])


def registry_entry(e):
    from subgrid.corridor_data import grid_for
    g, h, w = grid_for([float(x) for x in e['bounds']])
    return {'aoi_id': e['aoi_id'], 'split': SPLIT, 'bounds': [float(x) for x in e['bounds']],
            'dir': str(NEW / 'aois' / e['aoi_id']), 'transform': list(g)[:6], 'shape': [h, w], 'crs': 'EPSG:3301'}


def moss_registry(_):
    path = MOSS / 'aois.json'
    require(not path.exists(), f'{path} exists')
    MOSS.mkdir(parents=True, exist_ok=True)
    save(path, {'created_utc': now(), 'source_commit': commit(), 'cohort_sha256': sha(NEW / 'cohort.json'),
                'aois': [registry_entry(e) for e in load(NEW / 'cohort.json')['aois']]})
    print('MOSS registry', path)


def area_check(e, cache_valid, wp0_valid, spans, moss, labels):
    """One area's Stage 1 record and the drop rule (valid < 0.98, or no MOSS, or no labels)."""
    reasons = []
    if cache_valid is None or cache_valid < MIN_VALID:
        reasons.append('valid fraction below 0.98' if cache_valid is not None else 'no feature cache')
    if not moss or not moss.get('complete'):
        reasons.append('MOSS missing or incomplete')
    if not labels:
        reasons.append('labels missing')
    long_ = sum(s['stratum'] == 'long' for s in spans)
    return {'aoi_id': e['aoi_id'], 'cache_valid_fraction': cache_valid, 'wp0_valid_fraction': wp0_valid,
            'eligible_spans': len(spans), 'eligible_long': long_, 'eligible_short': len(spans) - long_,
            'eligible_ways': len({s['way'] for s in spans}), 'moss': moss, 'labels': labels,
            'dropped': bool(reasons), 'drop_reasons': reasons}


def moss_status(aid, registry):
    import rasterio
    d = MOSS / 'work' / aid
    if not (d / 'inference.json').exists():
        return None
    inf, man = load(d / 'inference.json'), load(d / 'input_manifest.json')
    hashes_ok = (sha(d / 's2_stack.npz') == man['sha256'] == inf['input_sha256']
                 and all(sha(d / f) == h for f, h in inf['outputs'].items()))
    with rasterio.open(d / 'moss_p10_max.tif') as src:
        arr = src.read(1)
        grid_ok = list(src.transform)[:6] == registry['transform'] and list(arr.shape) == registry['shape']
    rules = [t['rule'] for t in man['tiles']]
    finite = float(np.isfinite(arr).mean())
    return {'tiles': len(rules), 'tile_rules': {k: rules.count(k) for k in sorted(set(rules))},
            'items_searched': man['search']['n_items'], 'items_used': len(man['items']),
            'acquire_failures': len(man['failures']), 'finite_fraction_10m': round(finite, 6),
            'fraction_10m_max_ge_0_5': round(inf['fraction_10m_max_ge_0_5'], 4),
            'checkpoint_matches': inf['checkpoint_sha256'] == MOSS_CHECKPOINT_SHA256, 'hashes_ok': hashes_ok,
            'grid_ok': grid_ok, 'outputs': inf['outputs'],
            'complete': bool(hashes_ok and grid_ok and finite == 1.0 and inf['checkpoint_sha256'] == MOSS_CHECKPOINT_SHA256)}


def label_counts(y, cls):
    from subgrid.linear_v4_data import CLASSES
    return {'positive_px': int((y == 1).sum()), 'ignore_px': int((y == -1).sum()),
            'positive_by_class_px': {CLASSES[c]: int((cls == c).sum()) for c in CLASSES}}


def replaced_cohort(first, selection):
    """Keep first-cohort areas that the border-tested selection also holds; add its other windows as new ids."""
    chosen = {tuple(c['bounds']) for c in selection}
    kept = [e for e in first if tuple(e['bounds']) in chosen]
    dropped = [e for e in first if tuple(e['bounds']) not in chosen]
    have = {tuple(e['bounds']) for e in first}
    added = [dict(c, aoi_id=f'new_{FIRST_NEW_ID + k:02d}', split=SPLIT, replaces_window_id=c['window_id'])
             for k, c in enumerate(c for c in selection if tuple(c['bounds']) not in have)]
    return kept + added, dropped, added


def replace_border(args):
    import shutil
    pre_path = (args.precheck / 'precheck.json').resolve()
    pre = load(pre_path)
    require(pre['criteria'].get('min_inside_estonia') == MIN_INSIDE, 'The pre-check has no border test')
    require(pre['enough'] and len(pre['selection']) == N, 'The border-tested pre-check did not select 8 windows')
    for f in (NEW / 'cohort.json', MOSS / 'aois.json', NEW / 'labels' / 'labels_summary.json'):
        o = f.with_name(f.stem + '_original.json')
        require(not o.exists(), f'{o} exists')
        shutil.copy2(f, o)
    first = load(NEW / 'cohort_original.json')
    aois, dropped, added = replaced_cohort(first['aois'], pre['selection'])
    country = estonia()
    record = {'utc': now(), 'source_commit': commit(), 'precheck': str(pre_path.relative_to(ROOT)),
              'precheck_sha256': sha(pre_path), 'first_cohort_sha256': sha(NEW / 'cohort_original.json'),
              'estonia_boundary_sha256': sha(ESTONIA),
              'dropped': {e['aoi_id']: inside_fraction(e['bounds'], country) for e in dropped},
              'added': [e['aoi_id'] for e in added],
              'reason': 'D1 requires Estonian windows; the Stage 0 pre-check had no border test. '
                        'Approved by the user on 30 December 2026.'}
    save(NEW / 'cohort.json', dict(first, aois=aois, replacements=[record]))
    save(NEW / 'cohort_replacements.json', dict(first, aois=added, note='Replacement areas only, for acquisition.'))
    (MOSS / 'aois.json').unlink()
    moss_registry(None)
    (NEW / 'labels' / 'labels_summary.json').unlink()
    print('dropped', record['dropped'], 'added', [(e['aoi_id'], e['bounds']) for e in added])


def finite_matches_valid(p, valid):
    return bool(np.array_equal(np.isfinite(p), valid))


def new_item(aid):
    with np.load(NEW / 'cache' / f'{aid}.npz') as z:
        valid = z['valid']
        return dict(aid=aid, valid=valid, shape=valid.shape, X=np.concatenate([z['X3'], z['X4']], axis=-1))


def fit(_):
    import os
    from subgrid import linear_v4 as v4
    from subgrid import pv4_refit
    from subgrid import shared_training as st
    out = RUN / 'fits'
    require(not out.exists(), f'{out} exists')
    require(sha(RUN / 'stage1.json') == STAGE1_SHA256, 'stage1.json changed')
    s1 = load(RUN / 'stage1.json')
    require(s1['enough'] and s1['cohort_sha256'] == sha(NEW / 'cohort.json'), 'Stage 1 record does not match')
    for rel, h in s1['inputs'].items():
        if rel.endswith('.npz') and '/cache/' in rel:
            require(sha(ROOT / rel) == h, f'Feature cache changed: {rel}')
    shared = load(ROOT / SHARED / 'run' / 'fits.json')
    require(sha(ROOT / SHARED / 'run' / 'fits.json') == SHARED_FITS_SHA256, 'Shared-corridor fits.json changed')
    inp = st.Inputs(load(ROOT / SHARED / 'pool' / 'pool.json'))
    out.mkdir(parents=True)
    clfs, record = {}, {}
    for name, arm in FIT_ARMS.items():
        for seed in SEEDS:
            added, negs = st.arm_areas(arm)
            sources = [st.dev_source(inp.items[a]) for a in inp.train] + [st.added_source(a, m)
                                                                         for a, m in zip(added, negs)]
            X, y, _ = st.matrix(sources, seed)
            clf = v4.hgb(seed).fit(X, y)
            cols = list(range(X.shape[1]))
            inner = {a: pv4_refit.predict(clf, inp.items[a], cols) for a in inp.inner}
            if arm == 'A0':
                ref = inp.map_file(seed, 'inner_val')
            else:
                ref = ROOT / SHARED / 'run' / 'maps' / f'final_U_s{seed}.npz'
                require(sha(ref) == shared['units'][f'final_U_s{seed}.npz']['sha256'], f'{ref} changed')
            with np.load(ref) as z:
                same = st.identical(inner, {a: z[a] for a in inp.inner})
            require(same or seed != 0, f'{name} seed 0 does not reproduce the archived inner maps')
            clfs[(name, seed)] = (clf, cols)
            record[f'{name}_s{seed}'] = {'samples': int(len(y)), 'positives': int((y == 1).sum()),
                                         'columns': len(cols), 'n_iter': int(clf.n_iter_), 'added': added,
                                         'added_negatives': negs, 'inner_reference': str(Path(ref).relative_to(ROOT)),
                                         'inner_identical': same}
            print(name, seed, 'samples', len(y), 'inner identical', same, flush=True)
            del X, y
    maps = {k: {} for k in clfs}
    checks = {}
    for e in load(NEW / 'cohort.json')['aois']:
        it = new_item(e['aoi_id'])
        for k, (clf, cols) in clfs.items():
            p = pv4_refit.predict(clf, it, cols)
            require(finite_matches_valid(p, it['valid']), f"{e['aoi_id']} {k}: finite cells differ from valid")
            maps[k][e['aoi_id']] = p
        checks[e['aoi_id']] = {'valid_cells': int(it['valid'].sum()), 'finite_matches_valid': True}
        print(e['aoi_id'], 'predicted', flush=True)
        del it
    hashes = {}
    for (name, seed), m in maps.items():
        f = out / f'{name}_s{seed}.npz'
        np.savez_compressed(f, **m)
        hashes[f.name] = sha(f)
    save(out / 'fits.json', {'created_utc': now(), 'source_commit': commit(),
                             'code_sha256': {c: sha(ROOT / c) for c in CODE}, 'protocol_sha256': sha(ROOT / PROTOCOL),
                             'stage1_sha256': STAGE1_SHA256, 'cohort_sha256': sha(NEW / 'cohort.json'),
                             'shared_fits_sha256': SHARED_FITS_SHA256, 'inputs_sha256': inp.digests,
                             'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
                             'fits': record, 'areas': checks, 'maps_sha256': hashes,
                             'note': 'Data checks only. No map has been extracted, ranked or scored.'})
    print('maps', hashes)


def check(_):
    from subgrid import jepa_wp0 as w0
    out = RUN / 'stage1.json'
    require(not out.exists(), f'{out} exists')
    reg = {a['aoi_id']: a for a in load(MOSS / 'aois.json')['aois']}
    rows, inputs = [], {}
    for e in load(NEW / 'cohort.json')['aois']:
        aid, a = e['aoi_id'], reg[e['aoi_id']]
        cp = NEW / 'cache' / f'{aid}.npz'
        cache_valid = None
        if cp.exists():
            with np.load(cp) as z:
                require(list(z['valid'].shape) == a['shape'], f'{aid}: cache grid mismatch')
                cache_valid = round(float(z['valid'].mean()), 6)
            inputs[str(cp.relative_to(ROOT))] = sha(cp)
        valid, _ = w0.valid_mask(a)
        spans = w0.eligible_spans(a, w0.osm(a), valid)
        lp = NEW / 'labels' / f'{aid}.npz'
        labels = None
        if lp.exists():
            inputs[str(lp.relative_to(ROOT))] = sha(lp)
            with np.load(lp) as z:
                labels = label_counts(z['y'], z['cls'])
        for f in ('osm/overpass_power.json', 's2.tif', 'SCL.tif', 's2_multiyear.npz', 'manifest.json'):
            inputs[f'runs/ranking-new-areas-20261230/new/aois/{aid}/{f}'] = sha(Path(a['dir']) / f)
        rows.append(area_check(e, cache_valid, round(float(valid.mean()), 6), spans, moss_status(aid, a), labels)
                    | {'cells': int(np.prod(a['shape'])),
                       'osm_power_timestamp': load(Path(a['dir']) / 'osm' / 'overpass_power.json')['osm3s'].get(
                           'timestamp_osm_base')})
    kept = [r['aoi_id'] for r in rows if not r['dropped']]
    save(out, {'created_utc': now(), 'source_commit': commit(), 'code_sha256': {c: sha(ROOT / c) for c in CODE},
               'protocol_sha256': sha(ROOT / PROTOCOL), 'cohort_sha256': sha(NEW / 'cohort.json'),
               'moss_registry_sha256': sha(MOSS / 'aois.json'), 'inputs': inputs, 'areas': rows, 'kept': kept,
               'dropped': [r['aoi_id'] for r in rows if r['dropped']], 'enough': len(kept) >= N_MIN})
    for r in rows:
        print(r['aoi_id'], 'valid', r['cache_valid_fraction'], r['wp0_valid_fraction'], 'spans', r['eligible_spans'],
              r['eligible_long'], r['eligible_short'], 'MOSS', (r['moss'] or {}).get('complete'),
              'labels', bool(r['labels']), 'DROP ' + '; '.join(r['drop_reasons']) if r['dropped'] else '')
    print('kept', len(kept))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('precheck').add_argument('--out', type=Path, required=True)
    for c in ('cohort', 'moss-registry', 'check', 'fit'):
        sub.add_parser(c)
    for c in ('acquire', 'labels'):
        sub.add_parser(c).add_argument('--replacements', action='store_true')
    sub.add_parser('prepare').add_argument('--aid', default=None)
    sub.add_parser('replace-border').add_argument('--precheck', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'precheck':
        precheck(args.out)
    elif args.cmd in ('acquire', 'prepare', 'labels'):
        phd = use_new()
        if getattr(args, 'replacements', False):
            phd.COHORT = NEW / 'cohort_replacements.json'
        getattr(phd, args.cmd)(args)
    else:
        {'cohort': cohort, 'moss-registry': moss_registry, 'check': check, 'replace-border': replace_border, 'fit': fit}[args.cmd](args)


if __name__ == '__main__':
    main()
