"""Why are most mapped spans never found? A descriptive study of saved maps and images.

Protocol: tasks/Never-Found-Spans.md, revision 2 (28 December 2026). No model is fitted, and no threshold, filter,
linker or ranking is changed.

Commands (run from the repository root, each into a new directory)
  prepare --out DIR                         corridor and land-cover settings, background copies, maps per area
                                            and the photo sample. Opens no Sentinel-2 band and no model map
  freeze  --prepare DIR --photo CSV --out DIR [--user-continues TEXT]
                                            refuses uncommitted code, an incomplete photo record or a met stop
                                            rule; hashes the code, the protocol, the prepare outputs, the photo
                                            record and every input
  measure --freeze DIR --out DIR            once: questions 1 to 4, stability, settings, training coverage.
                                            The marker is created in the freeze folder with an exclusive open

Only the 16 training and 8 inner areas are read. The five outer areas are excluded: their images, labels and
maps are never loaded, and only the 24 allowed keys of the archived map file are read.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon

from subgrid import jepa_wp1
from subgrid import linear_v4 as v4
from subgrid.corridor_data import TO_LL, commit, load, now, sha
from subgrid.jepa_wp0 import power_index, way_line
from subgrid.power_span_profiles import context as land_context
from subgrid.ridge_response import REFIT_SHA256, cell_centres, position_peaks

REPO = Path(__file__).resolve().parent.parent

# ---------- inputs (relative to the data root) and their pins ----------

WP0 = 'runs/jepa-wp0-20261225/split_manifest.json'
REGISTRY = 'runs/moss-las/aois.json'
REFIT = 'runs/pv4-refit-20261225/refit/refit.json'
A0 = {'train': 'runs/pv4-refit-20261225/refit/P_v4_train_oof.npz',
      'inner_val': 'runs/pv4-refit-20261225/refit/P_v4_inner_val.npz'}
CACHE = str(v4.CACHE.relative_to(REPO))
SCORE = 'runs/temporal-stage2-20261226/score'
FEATURES = 'runs/temporal-stage2-20261226/features'
FITS = 'runs/temporal-stage2-20261226/fits'
ARCHIVE = 'runs/linear-v4/oof/P_v4.npz'
PROTOCOL = 'tasks/Never-Found-Spans.md'                     # relative to the repository
PHOTO = 'tasks/never-found-photo-check.csv'

PINS = {   # full SHA-256 where it is recorded in the code or task notes, otherwise the recorded prefix
    WP0: jepa_wp1.WP0_MANIFEST_SHA256,
    REFIT: REFIT_SHA256,
    A0['train']: '08a7a7941e9db6535d79ea9739ea33c6436db1dec83ad18dee06aff15613edf7',
    A0['inner_val']: '482b8a2311bc644281fd9d4b888e4b2f82f58656a378749f24ce3e32f29fe207',
    f'{SCORE}/spans.csv': '079b3eb8',
    f'{SCORE}/score.json': '8f7bb961',
    f'{FEATURES}/result.json': '22cfe8d4bf26c05a4ed9d10ff776fe639f53dcb34f476a1f82476895fdc3a160',
    f'{FEATURES}/median.npz': '44f45688',
    f'{FITS}/fits.json': '311cc93bf71d407ed7ac5a0891b4679988e0a4a821686ecd6d40c37c4a8d708f',
    ARCHIVE: '206491e9',
}
EXPECT = {'eligible': {'train': 185, 'inner_val': 62}, 'maps_per_partition': 26,
          'groups': {'G1': {'never_found': 131, 'eligible': 151, 'systems': 11},
                     'G2': {'never_found': 42, 'eligible': 96, 'systems': 8}}}
APPROVED_PROTOCOL_SHA256 = '133cf06d3a49f28f40225f45749db1b358f64f167e01596a7aa7ad9aca95d101'   # revision 2

# ---------- rules, fixed before measurement ----------

PARTS = ('train', 'inner_val')
CORRIDOR_POWER = ('line', 'minor_line')     # neighbours: any voltage, unknown included; cables never
OWN_M, REACH_M, ANGLE_DEG, MERGE_M = 15.0, 100.0, 20.0, 15.0
CLIP_M = 150.0
FLANK_M = (60.0, 150.0)
POWER_EXCLUDE_M = 40.0
TREE_CLASS, WC_NODATA = 10, 0
ONE_SIDED = 0.5
OFFSETS = (300.0, -300.0, 400.0, -400.0, 500.0, -500.0)
CLEARANCE_M = 100.0
MIN_COPIES = 20
STOP_SHARE = 0.25
CENTRE_M, MIN_CENTRE, MIN_FLANK, MIN_POOL = 15.0, 10, 20, 10
MAD_SCALE = 1.4826
DISC_M, OUTER_M, NORMAL_HALF_M, STRONG = 40.0, (40.0, 150.0), 15.0, 0.4
OTHER_POWER_M = 40.0
AUC_YES, AUC_NO, OFF_YES, OFF_NO = 0.70, 0.60, 0.20, 0.10
EPS = 1e-12
SETTING_SPANS, SETTING_SYSTEMS, STABILITY_SPANS = 10, 2, 10
PHOTO_SEED, PHOTO_PER_GROUP = 20261228, 10
PHOTO_COLUMNS = ('line_present', 'clearing_visible', 'several_lines', 'photo_year', 'note')
PHOTO_VALUES = ('yes', 'no', 'unsure')
SEEDS = (0, 1, 2, 3, 4)
IMAGES = ('scene', 'median')
LEAKED_FIRST = ('dev_05', 'dev_22')
SETTINGS = ('shared', 'single', 'forest', 'mixed', 'open')
MARKER = 'MEASURED'
MARKER_NOTE = ('measure started {time} under freeze {freeze}. Only the user may remove this marker, with a dated '
               'note in tasks/Never-Found-Spans.md.')
SENTINEL2_FILES = ('s2.tif', 'SCL.tif', 'B08.tif', 's2_multiyear.npz', 'median.npz', 'window.npz', 'cloudy.npz',
                   'extras.npz', 'counts.npz')

RULES = {
    'protocol': f'{PROTOCOL}, revision 2; approved SHA-256 {APPROVED_PROTOCOL_SHA256}',
    'population': 'the 185 training and 62 inner WP0 spans; never found = all 0 in every one of the 26 maps of '
                  'score/spans.csv; G1 = training component 1, G2 = every other span',
    'line_system': 'the spans.csv system label read together with its partition',
    'positions': 'both supports and the midpoint',
    'beside': 'projection on the span axis between the two supports (0 <= along <= length)',
    'neighbour': 'another power=line or minor_line crossing the normal through the midpoint 15-100 m away '
                 '(15 < |offset| <= 100) and within 20 degrees of the span there, direction ignored. A way crossing '
                 'within 15 m (and within 20 degrees) belongs to the span\'s own line and is never a neighbour. Per '
                 'side, sorted by offset, a new line counts only when more than 15 m beyond the last one counted',
    'corridor': 'the span axis plus every way with a neighbour crossing, clipped to along -150 .. length + 150',
    'flank': 'beside the span, 60-150 m from the nearest corridor line, leaving out cells within 40 m of any '
             'mapped power way (line, minor_line, cable)',
    'tree_share': 'WorldCover class 10 among flank cells, nodata 0 left out, not limited to Sentinel-2 valid cells. '
                  'Mean of the two sides. A side counts if its usable cells (on the grid, not nodata) reach half of '
                  'its expected cells (flank lattice cells, on or off the grid); otherwise the other side is used and '
                  'the span flagged; with neither, land cover is not assessed',
    'land_cover': 'power_span_profiles.context: forest >= 0.5, open < 0.2, mixed between; one-sided when both sides '
                  'count and differ by more than 0.5',
    'backgrounds': 'span and neighbours moved together +-300, +-400, +-500 m along the normal; kept if all three '
                   'positions lie on P_v4-cache valid cells and every moved line, beside the span, is more than '
                   '100 m from every mapped power way, cables included',
    'pool': 'one pool per area: the copies of all its eligible spans, found or not. An area with fewer than 20 '
            'copies with a value for the measure gives no AUC or background share, and its spans are not assessed',
    'stop_backgrounds': 'more than a quarter of the never-found spans of G1 or G2 in areas with fewer than 20 kept '
                        'copies: stop and ask before the freeze',
    'auc': 'within area: P(span > copy) + 0.5 P(tie); areas averaged, weighted by assessed spans of the group',
    'image_score': 'per band, median of valid cells within 15 m of the axis and beside the span minus the median of '
                   'valid flank cells; robust z against the area pool without the scored span\'s own copies (or the '
                   'copy\'s source span), 1.4826 MAD; sum of the four squares. Not assessed: < 10 centre or < 20 '
                   'flank cells, < 10 pool copies left, or a MAD of zero. Scene: WP0 validity (jepa_wp1.reflectance); '
                   'median: finite cells. Check: AUC against each span\'s own copies only (pairs pooled within '
                   'area, areas weighted by spans); a changed answer, or a check that cannot be computed, makes '
                   'question 1 unclear',
    'baseline_rank': 'ridge_response.position_peaks, 40 m disc, weakest of the three positions, A0',
    'off_axis': 'outer peak: highest value 40-150 m across the axis, either side, within 15 m of the normal through '
                'the position. Off-axis: every position reaches 0.4 in the disc or outer zone, not every position in '
                'the disc. Span share minus the area-weighted background share. At disc failures, how often the '
                'outer peak lies within 40 m of a power way other than the span\'s own line (its way, ways crossing '
                'within 15 m, ways through its supports)',
    'strong_response': 'all three positions reach 0.4 in the disc; archived and refitted, by area, description only',
    'answers': 'Q1 yes if AUC >= 0.70 in either image, no if <= 0.60 in both; Q2 yes >= 0.70, no <= 0.60; '
               'Q3 yes >= 0.20, no <= 0.10; otherwise unclear',
    'stability': 'each line system with spans in the group omitted in turn, and in G2 each component: its spans '
                 'and their copies dropped, MAD, 20-copy test and weights recomputed. Any change, including to '
                 'unclear, is unstable. Fewer than ten assessed spans: not possible. Q2 and Q3 with A0 seeds 0-4',
    'by_setting': 'answers only for a setting with at least ten assessed never-found spans from two or more '
                  'systems; crossed 2 x 3 table counts only; found spans figures only',
    'photo_sample': 'ten never-found spans per group: systems shuffled with random.Random(20261228), then one '
                    'random span from each system in turn',
    'photo_stop': 'line_present: three or more no in a group stops; no and unsure together reaching three need the '
                  'user\'s decision (--user-continues)',
}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


# ---------- configuration ----------

@dataclass(frozen=True)
class Config:
    root: Path = REPO                     # data root holding runs/
    repo: Path = REPO                     # code and protocol
    pins: dict = field(default_factory=lambda: dict(PINS))
    expect: dict | None = field(default_factory=lambda: json.loads(json.dumps(EXPECT)))

    def path(self, rel):
        return self.root / rel

    def pin(self, rel, digest):
        p = self.pins.get(rel)
        if p is not None and not digest.startswith(p):
            raise SystemExit(f'Pinned input changed: {rel} ({digest[:8]}, expected {p[:8]})')
        return digest

    def area_dir(self, entry):
        return self.root / entry['dir']

    def maps(self):
        """Every probability map measure reads: {(label, partition): relative path}."""
        out = {}
        for part in PARTS:
            out['A0_s0', part] = A0[part]
            for s in SEEDS[1:]:
                out[f'A0_s{s}', part] = f'{FITS}/A0_s{s}_{part}.npz'
        return out


# ---------- small helpers ----------

def clean(v):
    """JSON-safe copy: NaN and infinities become None, numpy scalars become Python numbers."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return v


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=1, allow_nan=False, ensure_ascii=False) + '\n')


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows([{k: ('' if v is None else v) for k, v in clean(r).items()} for r in rows])


def num(v):
    return np.nan if v is None else float(v)


def frame(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    u = (b - a) / length
    return a, b, length, u, np.array([-u[1], u[0]])


def strip(a, u, n, lo, hi, half=1e5):
    """Every point whose projection on the axis through a along u lies in [lo, hi]."""
    return Polygon([a + lo * u + half * n, a + hi * u + half * n, a + hi * u - half * n, a + lo * u - half * n])


def empty():
    return shapely.from_wkt('LINESTRING EMPTY')


def to_hex(g):
    return shapely.to_wkb(g, hex=True)


def from_hex(h):
    return shapely.from_wkb(h)


class Grid:
    """The area's 10 m lattice, extended beyond its bounds when needed."""

    def __init__(self, transform, shape):
        t = [float(x) for x in transform]
        require(t[1] == 0 and t[3] == 0, 'Rotated grids are not supported')
        self.t, self.shape = t, tuple(int(x) for x in shape)

    def lattice(self, bounds, margin=1):
        x0, y0, x1, y1 = bounds
        t = self.t
        c = np.arange(math.floor((x0 - t[2]) / t[0]) - margin, math.floor((x1 - t[2]) / t[0]) + margin + 1)
        r = np.arange(math.floor((y1 - t[5]) / t[4]) - margin, math.floor((y0 - t[5]) / t[4]) + margin + 1)
        cc, rr = np.meshgrid(c, r)
        rr, cc = rr.ravel(), cc.ravel()
        xy = np.column_stack([t[2] + (cc + .5) * t[0], t[5] + (rr + .5) * t[4]])
        return rr, cc, xy

    def inside(self, rows, cols):
        return (rows >= 0) & (rows < self.shape[0]) & (cols >= 0) & (cols < self.shape[1])

    def on_valid(self, valid, q):
        r, c, ok = v4.xy_to_rc(np.array([q], float), self.t, self.shape)
        return bool(ok[0]) and bool(valid[r[0], c[0]])


# ---------- power ways and corridor setting ----------

def power_ways(elements):
    """Every mapped power way (line, minor_line, cable) in EPSG:3301, with its tag and node IDs."""
    nodes, ways, _, _, _ = power_index(elements)
    out = []
    for wid in sorted(ways):
        w = ways[wid]
        line = way_line(w, nodes)
        if line is not None:
            out.append({'id': wid, 'power': w.get('tags', {}).get('power'), 'line': line,
                        'nodes': set(w.get('nodes', []))})
    return out


def union(lines):
    lines = [g for g in lines if g is not None and not g.is_empty]
    return shapely.union_all(lines) if lines else empty()


def crossings(a, b, ways, reach=REACH_M + 1.0):
    """Where power lines and minor lines cross the normal through the midpoint: offset (signed, along n) and the
    angle to the span, ignoring direction. Cables never."""
    a, b, _, u, n = frame(a, b)
    m = (a + b) / 2
    out = []
    for w in ways:
        if w['power'] not in CORRIDOR_POWER:
            continue
        c = np.asarray(w['line'].coords, float)[:, :2]
        al, ac = (c - m) @ u, (c - m) @ n
        seen = []
        for i in range(len(c) - 1):
            p, q = al[i], al[i + 1]
            if p == q or (p > 0 and q > 0) or (p < 0 and q < 0):
                continue
            t = p / (p - q)
            s = float(ac[i] + t * (ac[i + 1] - ac[i]))
            if abs(s) > reach or any(abs(s - s0) < 1e-6 for s0 in seen):
                continue
            d = c[i + 1] - c[i]
            angle = math.degrees(math.acos(min(1.0, abs(float(d @ u)) / float(np.linalg.norm(d)))))
            seen.append(s)
            out.append({'way': w['id'], 'offset': s, 'angle': angle})
    return out


def corridor(span, ways):
    """Neighbours and the corridor setting of one span."""
    cs = [c for c in crossings(span['a'], span['b'], ways) if c['angle'] <= ANGLE_DEG + EPS]
    own = {span['way']} | {c['way'] for c in cs if abs(c['offset']) <= OWN_M}
    near = [c for c in cs if c['way'] not in own and OWN_M < abs(c['offset']) <= REACH_M]
    counted = []
    for side in (1, -1):
        last = None
        for c in sorted((c for c in near if side * c['offset'] > 0), key=lambda c: abs(c['offset'])):
            if last is None or abs(c['offset']) - last > MERGE_M:
                counted.append(c)
                last = abs(c['offset'])
    outer = max(counted, key=lambda c: abs(c['offset'])) if counted else None
    support_ways = {w['id'] for w in ways if set(span['nodes']) & w['nodes']}
    return {'own_ways': sorted(own), 'support_ways': sorted(support_ways),
            'neighbour_ways': sorted({c['way'] for c in near}),
            'counted_offsets': sorted(round(c['offset'], 3) for c in counted),
            'neighbours': len(counted), 'outermost_m': abs(outer['offset']) if outer else None,
            'outermost_offset': outer['offset'] if outer else None,
            'corridor': 'shared' if counted else 'single'}


def corridor_geometry(span, ways, neighbour_ways):
    """(clipped neighbours for distances, neighbours beside the span for clearance), both untranslated."""
    a, b, length, u, n = frame(span['a'], span['b'])
    nb = union([w['line'] for w in ways if w['id'] in set(neighbour_ways)])
    return (nb.intersection(strip(a, u, n, -CLIP_M, length + CLIP_M)), nb.intersection(strip(a, u, n, 0.0, length)))


def corridor_lines(a, b, neighbours):
    return union([LineString([a, b]), neighbours])


def span_cells(grid, a, b, neighbours, power):
    """Centre and flank cells of a span or copy. neighbours: its clipped neighbour lines (already moved for a copy);
    power: every mapped power way. Flank cells may lie off the grid (needed for the expected count)."""
    a, b, length, u, n = frame(a, b)
    lines = corridor_lines(a, b, neighbours)
    region = lines.buffer(FLANK_M[1] + 1.0).intersection(strip(a, u, n, 0.0, length))
    rows, cols, xy = grid.lattice(region.bounds)
    rel = xy - a
    al, ac = rel @ u, rel @ n
    keep = (al >= 0) & (al <= length)
    rows, cols, xy, ac = rows[keep], cols[keep], xy[keep], ac[keep]
    pts = shapely.points(xy)
    d = shapely.distance(pts, lines)
    flank = (d >= FLANK_M[0]) & (d <= FLANK_M[1])
    if power is not None and not power.is_empty:
        flank &= shapely.distance(pts, power) > POWER_EXCLUDE_M
    centre = np.abs(ac) <= CENTRE_M
    inside = grid.inside(rows, cols)
    return {'centre': (rows[centre & inside], cols[centre & inside]),
            'flank': (rows[flank], cols[flank], np.sign(ac[flank]).astype(int), inside[flank])}


# ---------- land cover ----------

def tree_share(cells, wc):
    """Flank tree share from WorldCover classes, by side, with the half-cells rule and the one-sided flag."""
    rows, cols, side, inside = cells['flank']
    out = {}
    for name, s in (('pos', 1), ('neg', -1)):
        on = side == s
        expected = int(on.sum())
        cls = wc[rows[on & inside], cols[on & inside]]
        cls = cls[cls != WC_NODATA]
        out[f'flank_expected_{name}'] = expected
        out[f'flank_cells_{name}'] = int(cls.size)
        out[f'tree_{name}'] = float((cls == TREE_CLASS).mean()) if cls.size else None
        out[f'enough_{name}'] = bool(expected > 0 and cls.size >= 0.5 * expected)
    used = [k for k in ('pos', 'neg') if out[f'enough_{k}']]
    if len(used) == 2:
        share = (out['tree_pos'] + out['tree_neg']) / 2
        out['one_sided'] = bool(abs(out['tree_pos'] - out['tree_neg']) > ONE_SIDED)
    elif used:
        share = out[f'tree_{used[0]}']
        out['one_sided'] = None
    else:
        share = None
        out['one_sided'] = None
    out['sides_used'] = '+'.join(used) if used else 'none'
    out['one_side_flag'] = len(used) == 1
    out['tree_share'] = share
    out['land_cover'] = land_context(share) if share is not None else 'not assessed'
    return out


# ---------- backgrounds ----------

def background_copies(span, beside_neighbours, grid, valid, power):
    """The six moved copies of a span with their kept flag and reason."""
    a, b, _, _, n = frame(span['a'], span['b'])
    out = []
    for off in OFFSETS:
        d = off * n
        aa, bb = a + d, b + d
        pts = [aa, (aa + bb) / 2, bb]
        if not all(grid.on_valid(valid, q) for q in pts):
            out.append({'offset': off, 'kept': False, 'reason': 'position not on a valid cell'})
            continue
        moved = union([LineString([aa, bb]), affinity.translate(beside_neighbours, d[0], d[1])])
        if power is not None and not power.is_empty and shapely.distance(moved, power) <= CLEARANCE_M:
            out.append({'offset': off, 'kept': False, 'reason': 'moved line within 100 m of a power way'})
            continue
        out.append({'offset': off, 'kept': True, 'reason': ''})
    return out


def not_assessed_share(spans, kept_by_area):
    """Share of never-found spans per group in areas with fewer than 20 kept copies (the prepare stop rule)."""
    out = {}
    for g in ('G1', 'G2'):
        nf = [s for s in spans if s['group'] == g and s['never_found']]
        bad = [s for s in nf if kept_by_area.get(s['area'], 0) < MIN_COPIES]
        out[g] = {'never_found': len(nf), 'not_assessed': len(bad),
                  'share': len(bad) / len(nf) if nf else None,
                  'stop': bool(nf) and len(bad) / len(nf) > STOP_SHARE}
    return out


# ---------- photo sample ----------

def photo_sample(spans):
    """Ten never-found spans per group, spread over line systems, reproducibly."""
    out = []
    for g in ('G1', 'G2'):
        pool = defaultdict(list)
        for s in sorted((s for s in spans if s['group'] == g and s['never_found']), key=lambda s: s['key']):
            pool[s['system_key']].append(s)
        rng = random.Random(PHOTO_SEED)
        systems = sorted(pool)
        rng.shuffle(systems)
        chosen = []
        while len(chosen) < PHOTO_PER_GROUP and any(pool.values()):
            for k in systems:
                if pool[k] and len(chosen) < PHOTO_PER_GROUP:
                    s = rng.choice(pool[k])
                    pool[k].remove(s)
                    chosen.append(s)
        for i, s in enumerate(chosen, 1):
            a, b = np.asarray(s['a']), np.asarray(s['b'])
            row = {'sample_id': f'{g}-{i:02d}', 'group': g, 'partition': s['partition'], 'area': s['area'],
                   'pair': s['pair'], 'system': s['system_key']}
            for where, q in (('mid', (a + b) / 2), ('a', a), ('b', b)):
                lon, lat = TO_LL(float(q[0]), float(q[1]))
                row.update({f'{where}_x_3301': round(float(q[0]), 2), f'{where}_y_3301': round(float(q[1]), 2),
                            f'{where}_lon': round(lon, 7), f'{where}_lat': round(lat, 7)})
            out.append(row)
    return out


def read_photo_record(path, sample):
    """Check the user's orthophoto record against the sample; return rows by sample_id."""
    require(Path(path).is_file(), f'No photo record: {path}')
    with Path(path).open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r.get('sample_id'): r for r in rows}
    require(len(rows) == len(sample) and set(by_id) == {s['sample_id'] for s in sample},
            'The photo record must have exactly one row per sampled span')
    for s in sample:
        r = by_id[s['sample_id']]
        require((r.get('area'), r.get('pair')) == (s['area'], s['pair']), f'Photo record row differs: {s["sample_id"]}')
        for k in PHOTO_COLUMNS[:3]:
            require((r.get(k) or '').strip().lower() in PHOTO_VALUES, f'Incomplete photo record: {s["sample_id"]} {k}')
        y = (r.get('photo_year') or '').strip()
        require(y.isdigit() and 1990 <= int(y) <= 2100, f'Incomplete photo record: {s["sample_id"]} photo_year')
    return by_id


def photo_stop(record, sample):
    out = {}
    for g in ('G1', 'G2'):
        vals = [record[s['sample_id']]['line_present'].strip().lower() for s in sample if s['group'] == g]
        no, unsure = vals.count('no'), vals.count('unsure')
        out[g] = {'no': no, 'unsure': unsure, 'stop': no >= 3, 'user_decides': no < 3 and no + unsure >= 3}
    return out


# ---------- statistics ----------

def within_area_auc(span_vals, copy_vals):
    """span_vals, copy_vals: [(area, value)]. Only same-area pairs; ties count half; areas weighted by their spans.
    An area needs at least 20 copies with a value. Returns (auc or None, {area: (auc, spans, copies)})."""
    sv, cv = defaultdict(list), defaultdict(list)
    for a, v in span_vals:
        if v is not None and np.isfinite(v):
            sv[a].append(v)
    for a, v in copy_vals:
        if v is not None and np.isfinite(v):
            cv[a].append(v)
    per = {}
    for a in sorted(sv):
        c = np.asarray(cv.get(a, []), float)
        if len(c) < MIN_COPIES:
            continue
        s = np.asarray(sv[a], float)
        auc = float(((s[:, None] > c[None]).sum() + 0.5 * (s[:, None] == c[None]).sum()) / (len(s) * len(c)))
        per[a] = {'auc': auc, 'spans': len(s), 'copies': len(c)}
    w = sum(p['spans'] for p in per.values())
    return (sum(p['auc'] * p['spans'] for p in per.values()) / w if w else None), per


def assessed_areas(copy_vals):
    n = Counter(a for a, v in copy_vals if v is not None and np.isfinite(v))
    return {a for a, k in n.items() if k >= MIN_COPIES}


def robust_z(ref):
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0)
    return med, mad


def image_assessed(rec):
    return (rec is not None and rec['n_centre'] >= MIN_CENTRE and rec['n_flank'] >= MIN_FLANK
            and all(np.isfinite(num(x)) for x in rec['contrast']))


def image_scores(spans, copies, image):
    """Normalised image scores. Each item is scored against its area's pool without the copies of its own source
    span. Returns ({span key: score or None}, {copy id: score or None})."""
    pool = defaultdict(list)
    for c in copies:
        if image_assessed(c['image'][image]):
            pool[c['area']].append((c['source'], np.asarray(c['image'][image]['contrast'], float)))

    def score(area, source, rec):
        if not image_assessed(rec):
            return None
        ref = [v for s, v in pool[area] if s != source]
        if len(ref) < MIN_POOL:
            return None
        med, mad = robust_z(np.asarray(ref))
        if np.any(mad == 0):
            return None
        z = (np.asarray(rec['contrast'], float) - med) / (MAD_SCALE * mad)
        return float((z ** 2).sum())

    ss = {s['key']: score(s['area'], s['key'], s['image'][image]) for s in spans}
    cs = {c['id']: score(c['area'], c['source'], c['image'][image]) for c in copies}
    return ss, cs


def own_copy_auc(sel, copies, ss, cs, areas):
    """Each span compared only with its own copies; pooled pairs within area, areas weighted by their spans."""
    own = defaultdict(list)
    for c in copies:
        v = cs[c['id']]
        if v is not None:
            own[c['source']].append(v)
    per = defaultdict(lambda: [0.0, 0, 0])
    for s in sel:
        v = ss[s['key']]
        if v is None or s['area'] not in areas or not own[s['key']]:
            continue
        c = np.asarray(own[s['key']])
        per[s['area']][0] += float((v > c).sum() + 0.5 * (v == c).sum())
        per[s['area']][1] += len(c)
        per[s['area']][2] += 1
    w = sum(p[2] for p in per.values())
    return sum(p[0] / p[1] * p[2] for p in per.values()) / w if w else None


def weakest(rec):
    d = np.asarray([num(x) for x in rec['disc']], float)
    return float(np.min(d)) if np.isfinite(d).all() else None


def strong(rec):
    d = np.asarray([num(x) for x in rec['disc']], float)
    return bool(np.isfinite(d).all() and (d >= STRONG).all())


def off_axis(rec):
    d = np.asarray([num(x) for x in rec['disc']], float)
    o = np.asarray([num(x) for x in rec['outer']], float)
    reach = (np.nan_to_num(d, nan=-1) >= STRONG) | (np.nan_to_num(o, nan=-1) >= STRONG)
    return bool(reach.all() and not (np.nan_to_num(d, nan=-1) >= STRONG).all())


def answer_q1(aucs):
    vals = [v for v in aucs if v is not None]
    if not vals:
        return 'not assessed'
    if any(v >= AUC_YES - EPS for v in vals):
        return 'yes'
    if len(vals) == len(aucs) and all(v <= AUC_NO + EPS for v in vals):
        return 'no'
    return 'unclear'


def answer_auc(v):
    if v is None:
        return 'not assessed'
    return 'yes' if v >= AUC_YES - EPS else 'no' if v <= AUC_NO + EPS else 'unclear'


def answer_off(v):
    if v is None:
        return 'not assessed'
    return 'yes' if v >= OFF_YES - EPS else 'no' if v <= OFF_NO + EPS else 'unclear'


def measures(spans, copies, pick, label='A0_s0'):
    """Questions 1-3 for the spans selected by pick. Pools are built from every span and copy given."""
    sel = [s for s in spans if pick(s)]
    out = {'spans': len(sel), 'systems': len({s['system_key'] for s in sel})}
    q1 = {}
    for image in IMAGES:
        ss, cs = image_scores(spans, copies, image)
        cvals = [(c['area'], cs[c['id']]) for c in copies]
        auc, per = within_area_auc([(s['area'], ss[s['key']]) for s in sel], cvals)
        areas = set(per)
        assessed = [s for s in sel if ss[s['key']] is not None and s['area'] in areas]
        q1[image] = {'auc': auc, 'own_copies_auc': own_copy_auc(sel, copies, ss, cs, areas),
                     'assessed': len(assessed), 'assessed_systems': len({s['system_key'] for s in assessed}),
                     'areas': per}
    main = answer_q1([q1[i]['auc'] for i in IMAGES])
    check = answer_q1([q1[i]['own_copies_auc'] for i in IMAGES])
    q1['answer_main'], q1['answer_check'] = main, check
    q1['answer'] = main if check == main or main == 'not assessed' else 'unclear'
    q1['assessed'] = min(q1[i]['assessed'] for i in IMAGES)
    q1['assessed_systems'] = min(q1[i]['assessed_systems'] for i in IMAGES)
    out['q1'] = q1

    cvals = [(c['area'], weakest(c['maps'][label])) for c in copies]
    auc, per = within_area_auc([(s['area'], weakest(s['maps'][label])) for s in sel], cvals)
    assessed = [s for s in sel if s['area'] in per]
    out['q2'] = {'auc': auc, 'answer': answer_auc(auc), 'assessed': len(assessed),
                 'assessed_systems': len({s['system_key'] for s in assessed}), 'areas': per}

    areas = assessed_areas(cvals)
    assessed = [s for s in sel if s['area'] in areas]
    by_area = Counter(s['area'] for s in assessed)
    span_share = (sum(off_axis(s['maps'][label]) for s in assessed) / len(assessed)) if assessed else None
    bg = {}
    for a in by_area:
        cc = [c for c in copies if c['area'] == a]
        bg[a] = {'share': sum(off_axis(c['maps'][label]) for c in cc) / len(cc), 'copies': len(cc),
                 'spans': by_area[a], 'span_share': sum(off_axis(s['maps'][label]) for s in assessed
                                                        if s['area'] == a) / by_area[a]}
    bg_share = sum(bg[a]['share'] * by_area[a] for a in bg) / len(assessed) if assessed else None
    diff = span_share - bg_share if assessed else None
    fails = [(s, k) for s in assessed for k in range(3) if not num(s['maps'][label]['disc'][k]) >= STRONG]
    with_outer = [(s, k) for s, k in fails if np.isfinite(num(s['maps'][label]['outer'][k]))]
    near = [(s, k) for s, k in with_outer if num(s['maps'][label]['other_power_m'][k]) <= OTHER_POWER_M]
    strong_outer = [(s, k) for s, k in with_outer if num(s['maps'][label]['outer'][k]) >= STRONG]
    out['q3'] = {'span_share': span_share, 'background_share': bg_share, 'difference': diff,
                 'answer': answer_off(diff), 'assessed': len(assessed),
                 'assessed_systems': len({s['system_key'] for s in assessed}), 'areas': bg,
                 'disc_failures': len(fails), 'disc_failures_with_outer_peak': len(with_outer),
                 'outer_peak_near_other_power': len(near),
                 'outer_peak_near_other_power_share': len(near) / len(with_outer) if with_outer else None,
                 'disc_failures_outer_ge_0.4': len(strong_outer),
                 'of_which_near_other_power': sum(num(s['maps'][label]['other_power_m'][k]) <= OTHER_POWER_M
                                                  for s, k in strong_outer)}
    return out


def answers(m):
    return {'q1': m['q1']['answer'], 'q2': m['q2']['answer'], 'q3': m['q3']['answer']}


def omit(spans, copies, unit):
    kind, key = unit
    drop = {s['key'] for s in spans if (s['system_key'] if kind == 'system' else s['component']) == key}
    return [s for s in spans if s['key'] not in drop], [c for c in copies if c['source'] not in drop]


def stability(spans, copies, group, base):
    """Each line system with spans in the group omitted in turn, and in G2 each component."""
    members = [s for s in spans if s['group'] == group]
    units = [('system', k) for k in sorted({s['system_key'] for s in members})]
    if group == 'G2':
        units += [('component', k) for k in sorted({s['component'] for s in members})]
    pick = lambda s: s['group'] == group and s['never_found']
    out = {q: {'answer': base[q], 'omissions': {}} for q in ('q1', 'q2', 'q3')}
    for unit in units:
        sp, cp = omit(spans, copies, unit)
        m = measures(sp, cp, pick)
        for q in out:
            out[q]['omissions'][f'{unit[0]} {unit[1]}'] = (
                m[q]['answer'] if m[q]['assessed'] >= STABILITY_SPANS else 'not possible')
    for q, d in out.items():
        changed = [k for k, a in d['omissions'].items() if a != 'not possible' and a != d['answer']]
        impossible = [k for k, a in d['omissions'].items() if a == 'not possible']
        d['changed'], d['not_possible'] = changed, impossible
        d['status'] = ('unstable' if changed else 'check not possible' if impossible and len(impossible) == len(
            d['omissions']) else 'check not possible for some omissions' if impossible else 'stable')
    return out


def seed_agreement(spans, copies, group):
    pick = lambda s: s['group'] == group and s['never_found']
    out = {}
    for q in ('q2', 'q3'):
        per = {}
        for s in SEEDS:
            m = measures(spans, copies, pick, label=f'A0_s{s}')
            per[f'A0_s{s}'] = {'answer': m[q]['answer'],
                               'value': m[q]['auc'] if q == 'q2' else m[q]['difference']}
        out[q] = {'by_seed': per, 'agree_with_seed_0': sum(v['answer'] == per['A0_s0']['answer'] for v in per.values())}
    return out


def strip_answers(m):
    m = json.loads(json.dumps(clean(m)))
    for q in ('q1', 'q2', 'q3'):
        for k in ('answer', 'answer_main', 'answer_check'):
            m[q].pop(k, None)
    return m


def setting_of(s, setting):
    return s['corridor'] == setting if setting in ('shared', 'single') else s['land_cover'] == setting


def by_setting(spans, copies):
    out = {}
    for g in ('G1', 'G2'):
        out[g] = {}
        for st in SETTINGS:
            m = measures(spans, copies, lambda s: s['group'] == g and s['never_found'] and setting_of(s, st))
            for q in ('q1', 'q2', 'q3'):
                ok = m[q]['assessed'] >= SETTING_SPANS and m[q]['assessed_systems'] >= SETTING_SYSTEMS
                if not ok:
                    m[q]['answer'] = None
                    m[q]['note'] = 'figures only: fewer than ten assessed never-found spans or one system'
            out[g][st] = m
    return out


def crossed(spans):
    out = {}
    for g in ('G1', 'G2'):
        for nf in (True, False):
            tab = Counter((s['corridor'], s['land_cover']) for s in spans if s['group'] == g and s['never_found'] == nf)
            out[f'{g} {"never found" if nf else "found"}'] = {f'{c} / {l}': n for (c, l), n in sorted(tab.items())}
    return out


def found_figures(spans, copies):
    out = {}
    for g in ('G1', 'G2'):
        out[g] = {'all': strip_answers(measures(spans, copies, lambda s: s['group'] == g and not s['never_found']))}
        for st in SETTINGS:
            out[g][st] = strip_answers(measures(
                spans, copies, lambda s: s['group'] == g and not s['never_found'] and setting_of(s, st)))
    return out


def strong_by_area(spans):
    areas = sorted({s['area'] for s in spans}, key=lambda a: (a not in LEAKED_FIRST, LEAKED_FIRST.index(a)
                                                               if a in LEAKED_FIRST else 0, a))
    rows = []
    for a in areas:
        ss = [s for s in spans if s['area'] == a]
        nf = [s for s in ss if s['never_found']]
        row = {'area': a, 'partition': ss[0]['partition'], 'eligible': len(ss), 'never_found': len(nf)}
        for label, key in (('archived', 'archived'), ('refitted', 'A0_s0')):
            row[f'{label}_strong_all'] = sum(strong(s['maps'][key]) for s in ss) / len(ss)
            row[f'{label}_strong_never_found'] = (sum(strong(s['maps'][key]) for s in nf) / len(nf)) if nf else None
        rows.append(row)
    return rows


def training_coverage(spans, folds):
    """Eligible spans in each fit's training areas, by corridor and land-cover setting (descriptive)."""
    train = sorted({a for a in folds})
    fits = {f'fold_{k}': [a for a in train if folds[a] != k] for k in sorted(set(folds.values()))}
    fits['final'] = train
    out = {}
    for name, areas in fits.items():
        ss = [s for s in spans if s['partition'] == 'train' and s['area'] in areas]
        out[name] = {'areas': areas, 'spans': len(ss),
                     'by_setting': {f'{c} / {l}': n for (c, l), n in
                                    sorted(Counter((s['corridor'], s['land_cover']) for s in ss).items())}}
    return out


def summarise(spans, copies, folds):
    """Every answer and description, from the raw values alone."""
    groups, stab, seeds = {}, {}, {}
    for g in ('G1', 'G2'):
        m = measures(spans, copies, lambda s: s['group'] == g and s['never_found'])
        groups[g] = m
        stab[g] = stability(spans, copies, g, answers(m))
        seeds[g] = seed_agreement(spans, copies, g)
    flags = {g: {'one_side_used': sum(s['one_side_flag'] for s in spans if s['group'] == g and s['never_found']),
                 'one_sided': sum(bool(s['one_sided']) for s in spans if s['group'] == g and s['never_found']),
                 'land_cover_not_assessed': sum(s['land_cover'] == 'not assessed' for s in spans
                                                if s['group'] == g and s['never_found'])} for g in ('G1', 'G2')}
    return {'answers': {g: answers(groups[g]) for g in groups}, 'groups': groups, 'stability': stab,
            'seeds': seeds, 'by_setting': by_setting(spans, copies), 'crossed_counts': crossed(spans),
            'found_figures': found_figures(spans, copies), 'question_4': strong_by_area(spans),
            'training_coverage': training_coverage(spans, folds), 'land_cover_flags': flags}


# ---------- reading inputs ----------

_GUARD = {'check': None, 'hooked': False}


def _audit(event, args):
    if event == 'open' and _GUARD['check'] is not None and args and isinstance(args[0], (str, bytes, os.PathLike)):
        _GUARD['check'](os.fsdecode(args[0]))


@contextlib.contextmanager
def forbid(check):
    """Every Python-level open (an audit hook) and every rasterio.open goes through check while active."""
    import rasterio
    if not _GUARD['hooked']:
        sys.addaudithook(_audit)
        _GUARD['hooked'] = True
    original = rasterio.open

    def guarded(fp, *args, **kw):
        if isinstance(fp, (str, os.PathLike)):
            check(os.fspath(fp))
        return original(fp, *args, **kw)

    rasterio.open, _GUARD['check'] = guarded, check
    try:
        yield
    finally:
        rasterio.open, _GUARD['check'] = original, None


def prepare_check(cfg):
    """prepare may open no Sentinel-2 band and no model map."""
    maps = {os.path.abspath(cfg.path(p)) for p in list(cfg.maps().values()) + [ARCHIVE]}
    dirs = {os.path.abspath(cfg.path(d)) for d in (FITS, FEATURES)}

    def check(path):
        p = os.path.abspath(path)
        name = os.path.basename(p)
        if name in SENTINEL2_FILES or name.startswith('P_v4') or p in maps or os.path.dirname(p) in dirs:
            raise PermissionError(f'prepare may not open {path}')
    return check


class AllowedKeys:
    """An npz archive from which only the allowed keys may be read."""

    def __init__(self, z, allowed):
        self.z, self.allowed = z, set(allowed)

    def __getitem__(self, key):
        if key not in self.allowed:
            raise KeyError(f'Key not allowed: {key}')
        return self.z[key]

    def close(self):
        self.z.close()


def cache_valid(cfg, aid):
    """The valid array of the P_v4 cache, and nothing else from it."""
    with np.load(cfg.path(CACHE) / f'{aid}.npz') as z:
        return np.asarray(z['valid'], bool)


def worldcover(cfg, entry):
    import rasterio
    path = cfg.area_dir(entry) / 'worldcover.tif'
    with rasterio.open(path) as src:
        require(src.crs is not None and src.crs.to_epsg() == 3301 and src.shape == tuple(entry['shape'])
                and np.allclose(tuple(src.transform)[:6], entry['transform'], rtol=0, atol=1e-6),
                f'WorldCover grid differs: {entry["aoi_id"]}')
        return src.read(1)


def load_population(cfg):
    """WP0 spans of the training and inner areas joined to the Stage 2 span table."""
    wp0 = cfg.path(WP0)
    m = load(wp0)
    cfg.pin(WP0, sha(wp0))
    require(sha(cfg.path(REGISTRY)) == m['registry_sha256'], 'Area registry differs from WP0')
    refit = load(cfg.path(REFIT))
    cfg.pin(REFIT, sha(cfg.path(REFIT)))
    require(refit['wp0_manifest_sha256'] == sha(wp0), 'Refit was not made from this WP0 manifest')
    score = load(cfg.path(f'{SCORE}/score.json'))
    cfg.pin(f'{SCORE}/score.json', sha(cfg.path(f'{SCORE}/score.json')))
    spans_csv = cfg.path(f'{SCORE}/spans.csv')
    digest = cfg.pin(f'{SCORE}/spans.csv', sha(spans_csv))
    require(score['outputs_sha256']['spans.csv'] == digest, 'spans.csv differs from score.json')

    part = m['partition_of_area']
    comp_of = {a: c['component'] for c in m['components'] for a in c['areas']}
    rows = defaultdict(list)
    with spans_csv.open(newline='') as fh:
        for r in csv.DictReader(fh):
            rows[r['partition'], r['area'], r['pair']].append(r)
    registry = {e['aoi_id']: e for e in load(cfg.path(REGISTRY))['aois']}
    spans, areas = [], {}
    for p in PARTS:
        members = sorted(a for a, q in part.items() if q == p)
        for aid in members:
            for s in m['areas'][aid]['spans']:
                pair = '-'.join(map(str, sorted(s['nodes'])))
                rs = rows.pop((p, aid, pair), [])
                n_maps = len({r['map'] for r in rs})
                require(n_maps == len(rs) and (cfg.expect is None or n_maps == cfg.expect['maps_per_partition'])
                        and n_maps > 0, f'Span {aid} {pair} has {len(rs)} rows in spans.csv')
                systems = {r['system'] for r in rs}
                require(len(systems) == 1 and {int(r['component']) for r in rs} == {comp_of[aid]},
                        f'Inconsistent span rows: {aid} {pair}')
                system = systems.pop()
                spans.append({'key': f'{aid}:{pair}', 'partition': p, 'area': aid, 'component': comp_of[aid],
                              'system': system, 'system_key': f'{p}/{system}',
                              'group': 'G1' if p == 'train' and comp_of[aid] == 1 else 'G2',
                              'never_found': all(int(r['all']) == 0 for r in rs), 'way': s['way'],
                              'nodes': list(s['nodes']), 'pair': pair, 'stratum': s['stratum'], 'length_m': s['m'],
                              'a': list(s['a']), 'b': list(s['b'])})
            if m['areas'][aid]['spans']:
                areas[aid] = registry[aid]
    require(not rows, f'spans.csv has spans outside the WP0 training and inner areas: {sorted(rows)[:3]}')
    if cfg.expect is not None:
        for p, n in cfg.expect['eligible'].items():
            require(sum(s['partition'] == p for s in spans) == n, f'Eligible spans differ in {p}')
        for g, e in cfg.expect['groups'].items():
            ss = [s for s in spans if s['group'] == g]
            nf = [s for s in ss if s['never_found']]
            got = {'never_found': len(nf), 'eligible': len(ss), 'systems': len({s['system_key'] for s in nf})}
            require(got == e, f'{g} differs from the protocol: {got}')
    return m, refit, spans, areas


def area_power(cfg, m, entry):
    path = cfg.area_dir(entry) / 'osm' / 'overpass_power.json'
    require(sha(path) == m['areas'][entry['aoi_id']]['inputs_sha256']['osm/overpass_power.json'],
            f'OSM snapshot changed: {entry["aoi_id"]}')
    ways = power_ways(load(path)['elements'])
    return ways, union([w['line'] for w in ways])


# ---------- prepare ----------

def prepare(out, cfg=Config()):
    require(not out.exists(), f'Choose a new directory: {out}')
    with forbid(prepare_check(cfg)):
        return _prepare(out, cfg)


def _prepare(out, cfg):
    m, refit, spans, areas = load_population(cfg)
    inputs = {WP0: sha(cfg.path(WP0)), REGISTRY: sha(cfg.path(REGISTRY)), REFIT: sha(cfg.path(REFIT)),
              f'{SCORE}/score.json': sha(cfg.path(f'{SCORE}/score.json')),
              f'{SCORE}/spans.csv': sha(cfg.path(f'{SCORE}/spans.csv'))}
    geometry, copy_rows, area_rows, wc_maps = {}, [], [], {}
    for aid, entry in areas.items():
        cpath = cfg.path(CACHE) / f'{aid}.npz'
        require(sha(cpath) == refit['cache_sha256'][aid], f'P_v4 cache changed: {aid}')
        inputs[str(cpath.relative_to(cfg.root))] = refit['cache_sha256'][aid]
        valid = cache_valid(cfg, aid)
        require(valid.shape == tuple(entry['shape']), f'Cache grid differs: {aid}')
        ways, power = area_power(cfg, m, entry)
        inputs[f'{entry["dir"]}/osm/overpass_power.json'] = sha(cfg.area_dir(entry) / 'osm' / 'overpass_power.json')
        wc = worldcover(cfg, entry)
        inputs[f'{entry["dir"]}/worldcover.tif'] = sha(cfg.area_dir(entry) / 'worldcover.tif')
        wc_maps[aid] = wc
        grid = Grid(entry['transform'], entry['shape'])
        kept = 0
        for s in (s for s in spans if s['area'] == aid):
            c = corridor(s, ways)
            clipped, beside = corridor_geometry(s, ways, c['neighbour_ways'])
            lc = tree_share(span_cells(grid, s['a'], s['b'], clipped, power), wc)
            copies = background_copies(s, beside, grid, valid, power)
            kept += sum(x['kept'] for x in copies)
            s.update({k: c[k] for k in ('neighbours', 'outermost_m', 'outermost_offset', 'corridor')})
            s.update({k: lc[k] for k in ('tree_share', 'land_cover', 'one_sided', 'one_side_flag', 'sides_used')})
            s['copies_kept'] = sum(x['kept'] for x in copies)
            geometry[s['key']] = {'own_ways': c['own_ways'], 'support_ways': c['support_ways'],
                                  'neighbour_ways': c['neighbour_ways'], 'counted_offsets': c['counted_offsets'],
                                  'clipped_wkb': to_hex(clipped), 'beside_wkb': to_hex(beside), 'land': lc,
                                  'copies': copies}
            copy_rows += [{'area': aid, 'span': s['key'], 'group': s['group'], 'never_found': s['never_found'],
                           **x} for x in copies]
        area_rows.append({'area': aid, 'partition': m['partition_of_area'][aid],
                          'spans': sum(s['area'] == aid for s in spans),
                          'never_found': sum(s['area'] == aid and s['never_found'] for s in spans),
                          'copies_kept': kept, 'assessed': kept >= MIN_COPIES})
        print(aid, 'spans', area_rows[-1]['spans'], 'copies kept', kept,
              '' if kept >= MIN_COPIES else '(fewer than 20: not assessed)', flush=True)
    kept_by_area = {r['area']: r['copies_kept'] for r in area_rows}
    stop = not_assessed_share(spans, kept_by_area)
    sample = photo_sample(spans)

    out.mkdir(parents=True)
    fields = ['key', 'partition', 'area', 'component', 'system', 'group', 'never_found', 'way', 'pair', 'stratum',
              'length_m', 'neighbours', 'outermost_m', 'outermost_offset', 'corridor', 'tree_share', 'land_cover',
              'sides_used', 'one_side_flag', 'one_sided', 'copies_kept']
    setting_rows = []
    for s in spans:
        lc = geometry[s['key']]['land']
        setting_rows.append({**{k: s[k] for k in fields},
                             'ax': s['a'][0], 'ay': s['a'][1], 'bx': s['b'][0], 'by': s['b'][1],
                             'counted_offsets': ' '.join(map(str, geometry[s['key']]['counted_offsets'])),
                             **{k: lc[k] for k in ('flank_expected_pos', 'flank_cells_pos', 'tree_pos',
                                                    'flank_expected_neg', 'flank_cells_neg', 'tree_neg')}})
    write_csv(out / 'settings.csv', setting_rows)
    write_csv(out / 'backgrounds.csv', copy_rows)
    write_csv(out / 'areas.csv', area_rows)
    write_csv(out / 'photo_sample.csv', sample)
    write_csv(out / 'never-found-photo-check-template.csv',
              [{'sample_id': r['sample_id'], 'group': r['group'], 'area': r['area'], 'pair': r['pair'],
                **{k: '' for k in PHOTO_COLUMNS}} for r in sample])
    write_json(out / 'geometry.json', {'spans': spans, 'geometry': geometry})
    figures = draw_areas(out / 'figures', areas, spans, geometry, wc_maps, cfg, m)
    files = ['settings.csv', 'backgrounds.csv', 'areas.csv', 'photo_sample.csv',
             'never-found-photo-check-template.csv', 'geometry.json'] + figures
    write_json(out / 'prepare.json', {
        'created_utc': now(), 'source_commit': commit(), 'rules': RULES,
        'protocol_sha256': sha(cfg.repo / PROTOCOL), 'inputs_sha256': inputs,
        'counts': {g: {'eligible': sum(s['group'] == g for s in spans),
                       'never_found': sum(s['group'] == g and s['never_found'] for s in spans),
                       'shared': sum(s['group'] == g and s['corridor'] == 'shared' for s in spans),
                       'land_cover': dict(Counter(s['land_cover'] for s in spans if s['group'] == g))}
                   for g in ('G1', 'G2')},
        'copies_kept': {'by_area': kept_by_area, 'total': sum(kept_by_area.values())},
        'stop_backgrounds': stop, 'outputs_sha256': {f: sha(out / f) for f in files}})
    for g, d in stop.items():
        print(g, 'never found', d['never_found'], 'not assessed', d['not_assessed'],
              'STOP: ask the user before the freeze' if d['stop'] else '')
    print('photo sample', [(r['sample_id'], r['area'], r['pair']) for r in sample])
    print('Copy never-found-photo-check-template.csv to', PHOTO, 'and fill it in after the orthophoto check.')
    return stop


WC_COLOURS = {0: '#ffffff', 10: '#006400', 20: '#ffbb22', 30: '#ffff4c', 40: '#f096ff', 50: '#fa0000',
              60: '#b4b4b4', 70: '#f0f0f0', 80: '#0064c8', 90: '#0096a0', 95: '#00cf75', 100: '#fae6a0'}


def draw_areas(folder, areas, spans, geometry, wc_maps, cfg, m):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    folder.mkdir()
    classes = sorted(WC_COLOURS)
    cmap = ListedColormap([WC_COLOURS[c] for c in classes])
    norm = BoundaryNorm([c - 0.5 for c in classes] + [classes[-1] + 0.5], len(classes))
    names = []
    for aid, entry in areas.items():
        t = entry['transform']
        h, w = entry['shape']
        ext = (t[2], t[2] + w * t[0], t[5] + h * t[4], t[5])
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.imshow(wc_maps[aid], cmap=cmap, norm=norm, extent=ext, interpolation='nearest', alpha=0.6)
        ways, _ = area_power(cfg, m, entry)
        style = {'line': ('black', '-', 1.2), 'minor_line': ('dimgrey', '-', 0.8), 'cable': ('magenta', '--', 0.8)}
        for wy in ways:
            col, ls, lw = style.get(wy['power'], ('grey', ':', 0.5))
            for g in getattr(wy['line'], 'geoms', [wy['line']]):
                ax.plot(*g.xy, color=col, ls=ls, lw=lw)
        for s in (s for s in spans if s['area'] == aid):
            a, b, _, _, n = frame(s['a'], s['b'])
            for c in geometry[s['key']]['copies']:
                if c['kept']:
                    d = c['offset'] * n
                    ax.plot([a[0] + d[0], b[0] + d[0]], [a[1] + d[1], b[1] + d[1]], color='deepskyblue', lw=0.6)
            col = 'red' if s['corridor'] == 'shared' else 'blue'
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=3 if s['never_found'] else 1.2)
            mid = (a + b) / 2
            ax.annotate(s['land_cover'][0].upper() if s['land_cover'] != 'not assessed' else '?', mid, fontsize=6)
        ax.set_title(f'{aid}: red shared, blue single (thick: never found); cyan kept backgrounds; '
                     f'letters forest / mixed / open', fontsize=8)
        ax.set_aspect('equal')
        name = f'figures/{aid}.png'
        fig.savefig(folder.parent / name, dpi=110)
        plt.close(fig)
        names.append(name)
    return names


# ---------- freeze ----------

def uncommitted(repo):
    return subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests', PROTOCOL], cwd=repo,
                          capture_output=True, text=True).stdout.strip()


def code_hashes(repo):
    """This file (also when run as __main__) and every subgrid module loaded."""
    out = {str(Path(__file__).resolve().relative_to(repo)): sha(__file__)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if (name == 'subgrid' or name.startswith('subgrid.')) and f:
            out[str(Path(f).resolve().relative_to(repo))] = sha(f)
    return out


def measure_inputs(cfg, m, refit, areas):
    """Every input of measure with its check: (relative path, expected digest or None for 'record only')."""
    res = load(cfg.path(f'{FEATURES}/result.json'))
    fits = load(cfg.path(f'{FITS}/fits.json'))
    out = [(f'{FEATURES}/result.json', None), (f'{FEATURES}/median.npz', res['files_sha256']['median.npz']),
           (f'{FITS}/fits.json', None), (ARCHIVE, None)]
    for (label, part), rel in cfg.maps().items():
        out.append((rel, None if label == 'A0_s0' else fits['maps_sha256'][Path(rel).name]))
    for aid, entry in areas.items():
        for n in ('s2.tif', 'SCL.tif'):
            out.append((f'{entry["dir"]}/{n}', m['areas'][aid]['inputs_sha256'][n]))
        out.append((f'{entry["dir"]}/manifest.json', None))
    return out


def hash_inputs(cfg, listed):
    got = {}
    for rel, expected in listed:
        d = sha(cfg.path(rel))
        cfg.pin(rel, d)
        require(expected is None or d == expected, f'Input changed: {rel}')
        got[rel] = d
    return got


def freeze(prep, photo, out, cfg=Config(), user_continues=None):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = uncommitted(cfg.repo)
    require(not dirty, f'Commit the code and protocol before freezing:\n{dirty}')
    rec = load(prep / 'prepare.json')
    for f, h in rec['outputs_sha256'].items():
        require(sha(prep / f) == h, f'prepare output changed: {f}')
    stop = rec['stop_backgrounds']
    require(not any(d['stop'] for d in stop.values()),
            f'Stop rule met: more than a quarter of never-found spans not assessed {stop}. Ask the user.')
    with (prep / 'photo_sample.csv').open(newline='') as fh:
        sample = list(csv.DictReader(fh))
    photos = read_photo_record(photo, sample)
    pstop = photo_stop(photos, sample)
    require(not any(d['stop'] for d in pstop.values()),
            f'Photo stop rule met (three or more "no" in a group): {pstop}. Review the reference.')
    if any(d['user_decides'] for d in pstop.values()):
        require(bool(user_continues), f'"no" and "unsure" reach three in a group: {pstop}. The user decides; pass '
                                      '--user-continues with their decision to go on.')
    m, refit, spans, areas = load_population(cfg)
    for rel, h in rec['inputs_sha256'].items():
        require(sha(cfg.path(rel)) == h, f'Input changed since prepare: {rel}')
    extra = hash_inputs(cfg, measure_inputs(cfg, m, refit, areas))
    out.mkdir(parents=True)
    record = {'created_utc': now(), 'source_commit': commit(), 'rules': RULES,
              'code_sha256': code_hashes(cfg.repo), 'protocol_sha256': sha(cfg.repo / PROTOCOL),
              'protocol_matches_approved_revision': sha(cfg.repo / PROTOCOL) == APPROVED_PROTOCOL_SHA256,
              'protocol_changed_since_prepare': rec['protocol_sha256'] != sha(cfg.repo / PROTOCOL),
              'prepare_dir': str(prep.resolve()), 'prepare_sha256': sha(prep / 'prepare.json'),
              'prepare_outputs_sha256': rec['outputs_sha256'],
              'photo_record': str(Path(photo).resolve()), 'photo_record_sha256': sha(photo), 'photo_stop': pstop,
              'user_continues': user_continues, 'inputs_sha256': {**rec['inputs_sha256'], **extra},
              'libraries': libraries()}
    write_json(out / 'freeze.json', record)
    print('freeze', sha(out / 'freeze.json'))
    return record


def libraries():
    import rasterio
    import sklearn
    return {'python': sys.version, 'numpy': np.__version__, 'shapely': shapely.__version__,
            'rasterio': rasterio.__version__, 'scikit-learn': sklearn.__version__}


# ---------- measure ----------

def claim(marker, text):
    """Create the marker with an exclusive open: a second run cannot start."""
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f'Already measured or running; refused. {Path(marker).read_text()}')
    with os.fdopen(fd, 'w') as fh:
        fh.write(text)


def check_freeze(frz, cfg):
    path = frz / 'freeze.json'
    require(path.is_file(), f'No freeze record in {frz}: measure refuses to run')
    rec = load(path)
    current = code_hashes(cfg.repo)
    for f, h in rec['code_sha256'].items():
        require(current.get(f) == h, f'Code differs from the freeze: {f}')
    require(sha(cfg.repo / PROTOCOL) == rec['protocol_sha256'], 'Protocol differs from the freeze')
    prep = Path(rec['prepare_dir'])
    require(sha(prep / 'prepare.json') == rec['prepare_sha256'], 'prepare.json differs from the freeze')
    for f, h in rec['prepare_outputs_sha256'].items():
        require(sha(prep / f) == h, f'prepare output differs from the freeze: {f}')
    photo = Path(rec['photo_record'])
    require(photo.is_file() and sha(photo) == rec['photo_record_sha256'],
            'Photo record missing or changed since the freeze: measure refuses to run')
    for rel, h in rec['inputs_sha256'].items():
        require(sha(cfg.path(rel)) == h, f'Input differs from the freeze: {rel}')
    return rec, prep


def measure(frz, out, cfg=Config()):
    rec, prep = check_freeze(frz, cfg)
    require(not out.exists(), f'Choose a new directory: {out}')
    claim(frz / MARKER, MARKER_NOTE.format(time=now(), freeze=sha(frz / 'freeze.json')))
    out.mkdir(parents=True)
    m, refit, spans_wp0, areas = load_population(cfg)
    g = load(prep / 'geometry.json')
    spans, geometry = g['spans'], g['geometry']
    require([s['key'] for s in spans] == [s['key'] for s in spans_wp0], 'prepare spans differ from the inputs')
    allowed = sorted(a for a, p in m['partition_of_area'].items() if p in PARTS)
    raw_spans, raw_copies = raw_values(cfg, m, areas, spans, geometry, allowed)
    write_json(out / 'raw.json', {'note': 'raw values for every span and copy, saved before any answer',
                                  'spans': raw_spans, 'copies': raw_copies})
    raw_sha = sha(out / 'raw.json')
    summary = summarise(raw_spans, raw_copies, refit['train_oof_fold'])
    rows = span_measures(raw_spans, raw_copies)
    write_csv(out / 'measures.csv', rows)
    write_json(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'rules': RULES,
                                      'freeze_sha256': sha(frz / 'freeze.json'), 'raw_sha256': raw_sha,
                                      **summary})
    figures = draw_summary(out, summary)
    write_json(out / 'result.json', {'freeze_sha256': sha(frz / 'freeze.json'),
                                     'outputs_sha256': {f: sha(out / f) for f in
                                                        ['raw.json', 'measures.csv', 'summary.json'] + figures}})
    print('saved', out)
    for grp, a in summary['answers'].items():
        print(grp, a, {q: summary['stability'][grp][q]['status'] for q in a})
    return summary


def raw_values(cfg, m, areas, spans, geometry, allowed):
    """Image contrasts and map peaks for every span and copy. Checks first that the cache valid array equals the
    finite cells of every map used."""
    maps = {}
    for (label, part), rel in cfg.maps().items():
        maps[label, part] = np.load(cfg.path(rel))
    archive = AllowedKeys(np.load(cfg.path(ARCHIVE)), allowed)
    median = AllowedKeys(np.load(cfg.path(f'{FEATURES}/median.npz')), allowed)
    raw_spans, raw_copies = [], []

    def area_maps(aid):
        part = m['partition_of_area'][aid]
        pm = {label: np.asarray(maps[label, part][aid], np.float64) for label, p in maps if p == part}
        pm['archived'] = np.asarray(archive[aid], np.float64)
        return pm

    try:
        for aid in areas:                            # first: every map's finite cells equal the cache valid array
            valid = cache_valid(cfg, aid)
            for label, p in area_maps(aid).items():
                require(p.shape == valid.shape and np.array_equal(np.isfinite(p), valid),
                        f'Cache valid array differs from the finite cells of {label}: {aid}')
        for aid, entry in areas.items():
            valid = cache_valid(cfg, aid)
            pm = area_maps(aid)
            d = dict(entry, dir=str(cfg.area_dir(entry)))
            scene = jepa_wp1.reflectance(d)[0]
            med = np.asarray(median[aid], np.float64)
            require(scene.shape[1:] == valid.shape and med.shape == scene.shape, f'Image grid differs: {aid}')
            images = {'scene': scene, 'median': med}
            ways, power = area_power(cfg, m, entry)
            grid = Grid(entry['transform'], entry['shape'])
            xy = cell_centres(valid.shape, entry['transform'])
            for s in (s for s in spans if s['area'] == aid):
                geo = geometry[s['key']]
                rs, rc = item_values(s, geo, grid, xy, images, pm, power, ways)
                raw_spans.append(rs)
                raw_copies += rc
            print(aid, 'measured', flush=True)
    finally:
        for z in list(maps.values()) + [archive, median]:
            z.close()
    return raw_spans, raw_copies


def contrast(img, cells):
    rc, cc = cells['centre']
    rf, cf, _, inside = cells['flank']
    vc = img[:, rc, cc]
    vf = img[:, rf[inside], cf[inside]]
    vc = vc[:, np.isfinite(vc).all(0)]
    vf = vf[:, np.isfinite(vf).all(0)]
    con = (np.median(vc, 1) - np.median(vf, 1)) if vc.shape[1] and vf.shape[1] else np.full(img.shape[0], np.nan)
    return {'n_centre': int(vc.shape[1]), 'n_flank': int(vf.shape[1]), 'contrast': con.tolist()}


def zones(xy, a, b, offset):
    """Indices of cells in the outer zone of each position of a span moved by offset along its normal."""
    a, b, length, u, n = frame(a, b)
    a = a + offset * n
    rel = xy - a
    al, ac = rel @ u, np.abs(rel @ n)
    band = (ac >= OUTER_M[0]) & (ac <= OUTER_M[1])
    return [np.flatnonzero(band & (np.abs(al - t) <= NORMAL_HALF_M)) for t in (0.0, length / 2, length)]


def peaks(p, xy, a, b, offset, zone, other=None):
    a, b, _, _, n = frame(a, b)
    d = offset * n
    pts = np.array([a + d, (a + b) / 2 + d, b + d])
    flat = p.ravel()
    disc = position_peaks(p, xy, pts, DISC_M)
    outer, near = [], []
    for idx in zone:
        idx = idx[np.isfinite(flat[idx])]
        if not len(idx):
            outer.append(np.nan)
            near.append(np.nan)
            continue
        k = idx[int(np.argmax(flat[idx]))]
        outer.append(float(flat[k]))
        near.append(float(shapely.distance(shapely.Point(*xy[k]), other)) if other is not None and
                    not other.is_empty else np.inf)
    rec = {'disc': disc.tolist(), 'outer': outer}
    if other is not None:
        rec['other_power_m'] = near
    return rec


def item_values(s, geo, grid, xy, images, pm, power, ways):
    own = set(geo['own_ways']) | set(geo['support_ways'])
    other = union([w['line'] for w in ways if w['id'] not in own])
    clipped, beside = from_hex(geo['clipped_wkb']), from_hex(geo['beside_wkb'])
    cells = span_cells(grid, s['a'], s['b'], clipped, power)
    zone = zones(xy, s['a'], s['b'], 0.0)
    rs = {k: s[k] for k in ('key', 'area', 'partition', 'component', 'system', 'system_key', 'group', 'never_found',
                            'corridor', 'land_cover', 'one_sided', 'one_side_flag', 'tree_share')}
    rs['image'] = {k: contrast(img, cells) for k, img in images.items()}
    rs['maps'] = {label: peaks(p, xy, s['a'], s['b'], 0.0, zone, other) for label, p in pm.items()}
    copies = []
    _, _, _, _, n = frame(s['a'], s['b'])
    for c in geo['copies']:
        if not c['kept']:
            continue
        off = c['offset']
        d = off * n
        a2, b2 = list(np.asarray(s['a']) + d), list(np.asarray(s['b']) + d)
        cc = span_cells(grid, a2, b2, affinity.translate(clipped, d[0], d[1]), power)
        z2 = zones(xy, s['a'], s['b'], off)
        copies.append({'id': f'{s["key"]}@{off:+.0f}', 'source': s['key'], 'area': s['area'], 'offset': off,
                       'system_key': s['system_key'], 'component': s['component'],
                       'image': {k: contrast(img, cc) for k, img in images.items()},
                       'maps': {label: peaks(p, xy, s['a'], s['b'], off, z2)
                                for label, p in pm.items() if label != 'archived'}})
    return rs, copies


def span_measures(spans, copies):
    scores = {i: image_scores(spans, copies, i)[0] for i in IMAGES}
    rows = []
    for s in spans:
        row = {k: s[k] for k in ('key', 'area', 'partition', 'system_key', 'component', 'group', 'never_found',
                                 'corridor', 'land_cover')}
        for i in IMAGES:
            row[f'image_score_{i}'] = scores[i][s['key']]
        for label in ('A0_s0', 'archived'):
            row[f'weakest_{label}'] = weakest(s['maps'][label])
            row[f'strong_{label}'] = strong(s['maps'][label])
        row['off_axis_A0_s0'] = off_axis(s['maps']['A0_s0'])
        rows.append(row)
    return rows


def draw_summary(out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (out / 'figures').mkdir()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (q, title) in zip(axes, (('q1', 'Q1 image AUC'), ('q2', 'Q2 A0 AUC'), ('q3', 'Q3 off-axis difference'))):
        labels, vals = [], []
        for g, m in summary['groups'].items():
            if q == 'q1':
                for i in IMAGES:
                    labels.append(f'{g} {i}')
                    vals.append(m['q1'][i]['auc'])
            else:
                labels.append(g)
                vals.append(m[q]['auc'] if q == 'q2' else m[q]['difference'])
        ax.bar(range(len(vals)), [np.nan if v is None else v for v in vals], color='grey')
        ax.set_xticks(range(len(vals)), labels, fontsize=8)
        for y in ((AUC_NO, AUC_YES) if q != 'q3' else (OFF_NO, OFF_YES)):
            ax.axhline(y, color='k', lw=0.6, ls='--')
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'figures' / 'answers.png', dpi=110)
    plt.close(fig)
    return ['figures/answers.png']


# ---------- command line ----------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--prepare', type=Path, required=True)
    f.add_argument('--photo', type=Path, default=REPO / PHOTO)
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--user-continues', default=None,
                   help='the user\'s recorded decision to go on when "no" and "unsure" reach three in a group')
    mm = sub.add_parser('measure')
    mm.add_argument('--freeze', type=Path, required=True)
    mm.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'prepare':
        prepare(args.out)
    elif args.cmd == 'freeze':
        freeze(args.prepare, args.photo, args.out, user_continues=args.user_continues)
    else:
        measure(args.freeze, args.out)


if __name__ == '__main__':
    main()
