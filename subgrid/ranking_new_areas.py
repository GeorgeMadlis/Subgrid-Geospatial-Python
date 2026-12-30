"""New areas for testing the evidence ranking. See tasks/Ranking-New-Areas.md (revision 1).

Commands (run from the repository root)
  precheck --out DIR    Stage 0. Windows that pass D1 and D2 from the 2026-12-08 line snapshot, the earlier AOI boxes
                        and WorldCover only. No imagery is read. Writes precheck.json with every qualifying window in
                        the seeded order, the greedy spaced selection (at most 8) and, for each selected window, its
                        lines, distance to the nearest used area and the earlier areas that share its lines.

D1: windows 10 x 10 km centred every 2 km along OSM lines >= 110 kV, >= 6 km of >= 35 kV line inside, WorldCover tree
0.25-0.85, water < 0.10, valid > 0.98; >= 10 km from every used area and from each other; no >= 110 kV way sharing a
way ID, normalised name or end node (<= 1 m) with any >= 35 kV way of a fit area (the 16 WP0 training areas and the
7 U pool areas). D2: 8 windows, greedy in a shuffled order with seed 20261230; at least 6, or stop.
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
        'lines_sha256': sha(LINES), 'used_registries': {f: sha(ROOT / f) for f in USED}, 'wp0_sha256': sha(ROOT / WP0),
        'criteria': {'size_m': SIZE, 'step_m': STEP_M, 'min_distance_m': MIN_DISTANCE_M, 'min_line_m': MIN_LINE_M,
                     'worldcover': WC, 'seed': SEED, 'n': N, 'n_min': N_MIN,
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('precheck').add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    precheck(args.out)


if __name__ == '__main__':
    main()
