"""Power corridor rescoring under tasks/power-corridor-rescore-rules.md (approved 24 December 2026).

    python -m subgrid.power_corridor_rescore prepare --out runs/power-corridor-rescore-20261224
    python -m subgrid.power_corridor_rescore check --run runs/power-corridor-rescore-20261224
    python -m subgrid.power_corridor_rescore score --run runs/power-corridor-rescore-20261224

``prepare`` reads mapped reference lines and validity grids only. It builds corridors, open chains, ETAK-OSM
offsets, the shared-clearing figure and inspection maps, and writes ``groupings.json`` for the user.
``check`` reproduces the saved S0 values and the span trace (rules section 8, step 2) and stops on any mismatch.
``score`` runs Parts A and B once. It refuses to run unless check passed with this source file and the rules
file and groupings match the SHA-256 hashes frozen in tasks/power-corridor-rescore-protocol.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import platform
import sys
import time
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, box, mapping, shape
from shapely.ops import substring

from subgrid import linear_v4 as v4, linear_v5 as v5
from subgrid.corridor_data import TO_M, commit, load, now, save, sha, voltage_kv
from subgrid.linear_v4_data import ETAK_LAYERS, FETCH_BUFFER_M, _lines, etak_class, osm_class, reference_lines
from subgrid.power_losses import angle, bend

# ---------- approved values (rules sections 2-7) ----------

RES = v4.RES
STEP = 10.0                 # corridor and line samples every 10 m
PARALLEL_DEG = 20.0         # parallel: directions differ by at most 20 degrees, modulo 180
DUPLICATE_M = 15.0          # [approved: 15 m]
GROUP_M = 100.0             # [approved: 100 m]
OVERLAP_M = 200.0           # [approved: 200 m]
T_PRIMARY = 40.0            # S0-S2
T_WIDE = 60.0               # S3
NEAR_HV_M = 40.0            # beyond this, a detection counts only if no other positive class matches
SHIFTS = (-500.0, -400.0, -300.0, 300.0, 400.0, 500.0)
EXCLUDE_M = 100.0           # shifted zones within 100 m of a mapped power line are dropped
OFFSET_M = 150.0            # signed offset to the nearest parallel detection within 150 m
RESPONSE = 0.4              # pixel response
SENSITIVITY_M = (50.0, 75.0, 150.0)
PROBE_SYSTEMS = 3           # [approved: three]
REACH_M = 400.0             # half-length of the transect used to find member lines (> any grouping limit)
PIXEL_STEP = 5.0            # pixel samples along a zone
SNAP_M = 30.0               # a span position must lie this close to a mapped hv line sample
C_CLASSES = ('C0', 'C1', 'C2')
CLASS_ORDER = ('U', 'A', 'B1', 'B2', 'C2', 'C1', 'C0')

ROOT = v5.ROOT
RULES = ROOT / 'tasks' / 'power-corridor-rescore-rules.md'
PROTOCOL = ROOT / 'tasks' / 'power-corridor-rescore-protocol.json'
RULES_APPROVED_SHA256 = '201b70dde907334eb74e9554e1f9469d9b21c44cd102f0dfba141d0427c988d1'
RAW = ROOT / 'data' / 'raw'
V6 = ROOT / 'runs' / 'power-hv-20261221'
V7 = ROOT / 'runs' / 'power-hv-20261222'
CACHED = ROOT / 'runs' / 'power-corridor-20261221'
MOSS_LAS = ROOT / 'runs' / 'moss-las'

COHORTS = {
    'v5_test': dict(cohort=v5.OUT / 'cohort-test.json', cache=v5.OUT / 'test_cache', labels=v5.OUT / 'test_labels',
                    etak=RAW / 'etak-linear-test-20261211', osm=RAW / 'osm-linear-test-20261211',
                    segments=v5.OUT / 'test_segments',
                    outputs={'v5 power': 'v5_stageB_power@p0.5', 'v5 LAS': 'v5_LAS'}),
    'v6_fresh': dict(cohort=V6 / 'fresh' / 'cohort.json', cache=V6 / 'fresh' / 'cache', labels=V6 / 'fresh' / 'labels',
                     etak=RAW / 'etak-linear-fresh-20261221', osm=RAW / 'osm-linear-fresh-20261221',
                     segments=V6 / 'test' / 'segments', results=V6 / 'test' / 'results.json',
                     outputs={'v6': 'v6', 'v5': 'v5', 'P_v4 + NFA': 'P_v4_nfa'}),
    'v7_fresh': dict(cohort=V7 / 'fresh' / 'cohort.json', cache=V7 / 'fresh' / 'cache', labels=V7 / 'fresh' / 'labels',
                     etak=RAW / 'etak-linear-fresh-20261222', osm=RAW / 'osm-linear-fresh-20261222',
                     segments=V7 / 'test' / 'segments', results=V7 / 'test' / 'results.json',
                     outputs={'v7': 'v7', 'v6': 'v6', 'v5': 'v5', 'v5 at 0.55': 'v5@0.55', 'P_v4 + NFA': 'P_v4_nfa'}),
}
EXPECTED = {   # rules section 8, step 2
    'v5_on_v5': {'hit_hv': 5577, 'n_hv': 13473},
    'v6': {'n_hv': 25209, 'C_hv': 0.521, 'K_hv': 0.496},
    'v7': {'C_hv': 0.322, 'K_hv': 0.197},
    'span_trace': {'n': 213, 'extraction': 154, 'strict_nfa': 10, 'disconnected': 17, 'ranking': 11, 'selected': 21},
    'test_v5_03': {'n': 104, 'extraction': 94},
    'wider_candidates_among_extraction': 74,
}
VARIANTS = {   # each row changes one thing from the row above (S0_domain only restricts S0 to the scored domain)
    'S0': dict(method='raster', dedupe=False, corridors=False, direction=False, T=T_PRIMARY, exclude=False),
    'S0_domain': dict(method='raster', dedupe=False, corridors=False, direction=False, T=T_PRIMARY, exclude=True),
    'D': dict(method='raster', dedupe=True, corridors=False, direction=False, T=T_PRIMARY, exclude=True),
    'G': dict(method='transect', dedupe=True, corridors=False, direction=False, T=T_PRIMARY, exclude=True),
    'S1': dict(method='transect', dedupe=True, corridors=True, direction=False, T=T_PRIMARY, exclude=True),
    'S2': dict(method='transect', dedupe=True, corridors=True, direction=True, T=T_PRIMARY, exclude=True),
    'S3': dict(method='transect', dedupe=True, corridors=True, direction=True, T=T_WIDE, exclude=True),
}

# Paths that prepare must never open: detections, probability maps, scores and their summaries.
FORBIDDEN = ('segments', 'test_pred', '/pred/', '/oof/', 'comparison', '/objects/', 'results', 'metrics',
             'span_trace', 'spans.csv', 'spans.json', 'review', 'diagnosis', 'moss_p10', 'unet', '/test/',
             'develop', 'floor', 'score', 'check.json', 'length/', 'radar/', '/s1/')


class CheckFailed(RuntimeError):
    pass


# ---------- geometry ----------

def tangents(geom, s):
    """Unit tangent at distance s along geom (scalar or array), from points 5 m either side."""
    s = np.asarray(s, float)
    length = shapely.length(geom)
    a = shapely.get_coordinates(shapely.line_interpolate_point(geom, np.maximum(s - STEP / 2, 0)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(geom, np.minimum(s + STEP / 2, length)))
    v = (b - a).reshape(-1, 2)
    norm = np.hypot(v[:, 0], v[:, 1])
    norm[norm == 0] = 1.0
    return v / norm[:, None]


def normals(t):
    """Left normals of unit tangents."""
    return np.column_stack([-t[:, 1], t[:, 0]])


def parallel(a, b):
    return bend(np.asarray(a, float), np.asarray(b, float)) <= PARALLEL_DEG


def runs_of(mask):
    """(start, stop) pairs of consecutive True values."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def segments(xy, t, lo, hi):
    n = normals(t)
    a = xy + n * np.asarray(lo, float)[:, None]
    b = xy + n * np.asarray(hi, float)[:, None]
    return shapely.linestrings(np.stack([a, b], axis=1))


def crossings(segs, geoms, tree):
    """Every point where a segment meets a geometry: (segment index, geometry index, xy)."""
    si, gi = tree.query(segs, predicate='intersects')
    if not len(si):
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
    pts, idx = shapely.get_coordinates(shapely.intersection(segs[si], geoms[gi]), return_index=True)
    return si[idx], gi[idx], pts


def line_direction_at(geoms, gi, pts):
    lines = geoms[gi]
    s = shapely.line_locate_point(lines, shapely.points(pts))
    return angle(tangents(lines, s))


def transect_hits(xy, t, deg, lo, hi, reach, geoms, tree, direction):
    """True where the transect [lo - reach, hi + reach] meets a detected line; parallel only if direction."""
    hit = np.zeros(len(xy), bool)
    if not len(xy) or not len(geoms):
        return hit
    segs = segments(xy, t, np.asarray(lo) - reach, np.asarray(hi) + reach)
    if not direction:
        si, _ = tree.query(segs, predicate='intersects')
        hit[si] = True
        return hit
    si, gi, pts = crossings(segs, geoms, tree)
    if len(si):
        ok = parallel(deg[si], line_direction_at(geoms, gi, pts))
        hit[si[ok]] = True
    return hit


def parallel_offsets(xy, t, deg, geoms, tree, reach=OFFSET_M):
    """Signed offset (left positive) to the nearest parallel detection within reach, else NaN."""
    out = np.full(len(xy), np.nan)
    if not len(xy) or not len(geoms):
        return out
    segs = segments(xy, t, np.full(len(xy), -reach), np.full(len(xy), reach))
    si, gi, pts = crossings(segs, geoms, tree)
    if not len(si):
        return out
    ok = parallel(deg[si], line_direction_at(geoms, gi, pts))
    off = np.einsum('ij,ij->i', pts - xy[si], normals(t)[si])
    for k, o in zip(si[ok], off[ok]):
        if not np.isfinite(out[k]) or abs(o) < abs(out[k]):
            out[k] = o
    return out


def envelope(xy, t, members):
    """Offsets of the outermost member lines on each transect (left positive). Zero is always inside."""
    lo, hi = np.zeros(len(xy)), np.zeros(len(xy))
    if not len(xy):
        return lo, hi
    segs = segments(xy, t, np.full(len(xy), -REACH_M), np.full(len(xy), REACH_M))
    n = normals(t)
    for g in members:
        si, gi, pts = crossings(segs, np.asarray([g], dtype=object), shapely.STRtree([g]))
        if not len(si):
            continue
        off = np.einsum('ij,ij->i', pts - xy[si], n[si])
        order = np.lexsort((np.abs(off), si))
        first = order[np.r_[True, np.diff(si[order]) != 0]]
        k, o = si[first], off[first]       # the crossing of this member nearest to each sample
        lo[k] = np.minimum(lo[k], o)
        hi[k] = np.maximum(hi[k], o)
    return lo, hi


# ---------- reference lines ----------

def area_entries(cohort):
    return load(COHORTS[cohort]['cohort'])['aois']


def reference_area(cohort, entry):
    """Validity grid and saved reference lines only."""
    c = COHORTS[cohort]
    aid = entry['aoi_id']
    with np.load(c['cache'] / f'{aid}.npz') as z:
        valid, transform = z['valid'], z['transform']
    return dict(aid=aid, cohort=cohort, valid=valid, shape=valid.shape, transform=transform,
                ref=load(c['labels'] / f'{aid}_reference_epsg3301.geojson')['features'],
                bounds=tuple(entry['bounds']), stratum=entry.get('stratum'))


def scoring_area(cohort, entry):
    """The fields power_hv.counts and linear_v4.sample_class read, as power_hv_test.fresh_items loads them."""
    area = reference_area(cohort, entry)
    with np.load(COHORTS[cohort]['labels'] / f"{area['aid']}.npz") as lab:
        area['d'] = {c: lab[f'd{c}'].astype('float32') for c in v4.ALL_CLASSES}
    area['fold'] = -1
    return area


def raw_attributes(aid, etak_dir, osm_dir):
    """Voltage and source ID for each line linear_v4_data.reference_lines returns, in the same order."""
    out = []
    for layer in ETAK_LAYERS:
        p = etak_dir / aid / f'{layer}.geojson'
        if not p.exists():
            continue
        for f in load(p)['features']:
            if etak_class(layer, f['properties']) is None or f.get('geometry') is None:
                continue
            for g in _lines(shape(f['geometry'])):
                if g.length > 0:
                    kv = f['properties'].get('nimipinge') if layer == 'e_601_elektriliin_j' else None
                    out.append(dict(source='etak', source_id=str(f['properties'].get('etak_id')), kv=kv))
    op = osm_dir / aid / 'overpass_linear.json'
    if op.exists():
        for el in load(op)['elements']:
            if el['type'] != 'way' or len(el.get('geometry', [])) < 2:
                continue
            tags = el.get('tags', {})
            if osm_class(tags) is None:
                continue
            if LineString([TO_M(q['lon'], q['lat']) for q in el['geometry']]).length > 0:
                out.append(dict(source='osm', source_id=str(el['id']), kv=voltage_kv(tags)))
    return out


def make_line(geom, number, source='etak', source_id=None, kv=330.0, feature=0, part=0):
    return dict(id=f'L{number:03d}', geom=geom, source=source,
                source_id=str(number if source_id is None else source_id), kv=float(kv), feature=feature, part=part)


def hv_lines(area):
    """>= 110 kV lines clipped to the AOI in linear_v4.ref_samples order, with voltage and source ID."""
    c = COHORTS[area['cohort']]
    refs = reference_lines(area['aid'], c['etak'], c['osm'])
    attrs = raw_attributes(area['aid'], c['etak'], c['osm'])
    if len(refs) != len(attrs) or any(r['source'] != a['source'] for r, a in zip(refs, attrs)):
        raise ValueError(f"raw attributes do not align with reference lines in {area['aid']}")
    fetch = box(*area['bounds']).buffer(FETCH_BUFFER_M)
    kept = [(r, a) for r, a in zip(refs, attrs) if not r['geom'].intersection(fetch).is_empty]
    if len(kept) != len(area['ref']):
        raise ValueError(f"raw reference lines differ from the saved reference in {area['aid']}")
    aoi = box(*area['bounds'])
    lines = []
    for n, ((r, a), f) in enumerate(zip(kept, area['ref'])):
        if f['properties']['cls'] != r['cls'] or f['properties']['source'] != r['source']:
            raise ValueError(f"saved reference feature {n} differs in {area['aid']}")
        if r['cls'] != 1:
            continue
        g = shape(f['geometry'])
        if g.hausdorff_distance(r['geom'].intersection(fetch)) > 0.01:
            raise ValueError(f"saved hv geometry {n} differs from the raw line in {area['aid']}")
        if a['kv'] is None or a['kv'] < 110:
            raise ValueError(f"hv line {n} has no voltage of at least 110 kV in {area['aid']}")
        clipped = g.intersection(aoi)        # as linear_v4.ref_samples
        parts = [clipped] if isinstance(clipped, LineString) else [
            x for x in getattr(clipped, 'geoms', []) if isinstance(x, LineString)]
        for j, ln in enumerate(parts):
            if ln.length < STEP:
                continue
            lines.append(make_line(ln, len(lines), a['source'], a['source_id'], a['kv'], feature=n, part=j))
    return lines


def add_stations(line, area):
    g = line['geom']
    s = np.arange(STEP / 2, g.length, STEP)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
    t = tangents(g, s)
    rows, cols, ok = v4.xy_to_rc(xy, area['transform'], area['shape'])
    valid = ok.copy()
    valid[ok] = area['valid'][rows[ok], cols[ok]]
    line.update(s=s, xy=xy, t=t, deg=angle(t), rc=np.column_stack([rows, cols]), valid=valid)


def rank_of(lines):
    """Lines in order of voltage, then length, then source ID (rules section 2)."""
    def key(i):
        L = lines[i]
        sid = L['source_id']
        return (-L['kv'], -round(L['geom'].length, 6), L['source'], (0, int(sid)) if sid.isdigit() else (1, sid),
                L['part'], i)
    order = sorted(range(len(lines)), key=key)
    return {i: r for r, i in enumerate(order)}


def near_line(points, deg, line, target=None):
    """Distance to target (default: the line), and the bend to the line at the nearest point."""
    target = line['geom'] if target is None else target
    d = shapely.distance(points, target)
    q = shapely.get_coordinates(shapely.shortest_line(points, target))[1::2]
    s = shapely.line_locate_point(line['geom'], shapely.points(q))
    return d, bend(deg, angle(tangents(line['geom'], s)))


def across(L, target, line, limit):
    """For each station of L: distance to the nearest crossing of target on its transect within limit, where
    `line` is parallel there (NaN where none), and the along-line position of that crossing on `line`."""
    dist, pos = np.full(len(L['s']), np.nan), np.full(len(L['s']), np.nan)
    if target is None or not len(L['s']):
        return dist, pos
    segs = segments(L['xy'], L['t'], np.full(len(L['s']), -limit), np.full(len(L['s']), limit))
    si, _, pts = crossings(segs, np.asarray([target], dtype=object), shapely.STRtree([target]))
    if not len(si):
        return dist, pos
    sj = shapely.line_locate_point(line['geom'], shapely.points(pts))
    ok = parallel(L['deg'][si], angle(tangents(line['geom'], sj)))
    off = np.abs(np.einsum('ij,ij->i', pts - L['xy'][si], normals(L['t'])[si]))
    si, off, sj = si[ok], off[ok], sj[ok]
    if len(si):
        order = np.lexsort((off, si))
        first = order[np.r_[True, np.diff(si[order]) != 0]]
        dist[si[first]], pos[si[first]] = off[first], sj[first]
    return dist, pos


def deduplicate(lines, limit=DUPLICATE_M):
    """A station is a duplicate if its transect meets a higher-ranked parallel hv line within the limit."""
    rank = rank_of(lines)
    for i, L in enumerate(lines):
        L['rank'] = rank[i]
        L['dup_of'] = np.full(len(L['s']), -1)
        best = np.full(len(L['s']), np.inf)
        for j, M in enumerate(lines):
            if j == i or rank[j] > rank[i] or M['geom'].distance(L['geom']) > limit:
                continue
            d, _ = across(L, M['geom'], M, limit)
            m = np.isfinite(d) & (rank[j] < best)
            L['dup_of'][m] = j
            best[m] = rank[j]
        L['kept'] = L['dup_of'] < 0


def piece_geom(L, a, b):
    g = substring(L['geom'], max(L['s'][a] - STEP / 2, 0.0), min(L['s'][b - 1] + STEP / 2, L['geom'].length))
    return g if isinstance(g, LineString) and g.length > 0 else LineString([L['xy'][a], L['xy'][b - 1] + 1e-6])


def kept_geometry(L):
    parts = [piece_geom(L, a, b) for a, b in runs_of(L['kept'])]
    return shapely.union_all(parts) if parts else None


def station_index(L, s):
    return np.clip(np.rint((np.asarray(s) - STEP / 2) / STEP).astype(int), 0, len(L['s']) - 1)


def nearest_kept(L, s):
    """Index of the kept station nearest to each along-line distance s."""
    idx = np.flatnonzero(L['kept'])
    pos = np.clip(np.searchsorted(L['s'][idx], s), 1, len(idx) - 1) if len(idx) > 1 else np.zeros(len(s), int)
    left, right = idx[np.maximum(pos - 1, 0)], idx[pos]
    return np.where(np.abs(L['s'][left] - s) <= np.abs(L['s'][right] - s), left, right)


def link(lines, limit, overlap=OVERLAP_M):
    """Mark stations that share a corridor: the transect meets a parallel kept line within `limit`, over a
    stretch of at least `overlap` of consecutive kept stations."""
    kept = [kept_geometry(L) for L in lines]
    for L in lines:
        L['shared'] = np.zeros(len(L['s']), bool)
    edges = []
    for i, L in enumerate(lines):
        for j, M in enumerate(lines):
            if j == i or kept[j] is None or kept[i] is None or kept[j].distance(kept[i]) > limit:
                continue
            d, sj = across(L, kept[j], M, limit)
            ok = L['kept'] & np.isfinite(d)
            for a, z in runs_of(ok):
                if (z - a) * STEP < overlap - 1e-9:
                    continue
                ks = np.arange(a, z)
                kj = nearest_kept(M, sj[ks])
                L['shared'][ks] = True
                span = np.arange(kj.min(), kj.max() + 1)
                M['shared'][span[M['kept'][span]]] = True
                edges.extend(zip([i] * len(ks), ks.tolist(), [j] * len(ks), kj.tolist()))
    return edges


def make_pieces(lines):
    pieces = []
    for i, L in enumerate(lines):
        L['piece'] = np.full(len(L['s']), -1)
        number = 0
        for a, b in runs_of(L['kept']):
            cuts = [a] + [k for k in range(a + 1, b) if L['shared'][k] != L['shared'][k - 1]] + [b]
            for x, y in zip(cuts[:-1], cuts[1:]):
                L['piece'][x:y] = len(pieces)
                pieces.append(dict(id=f"{L['id']}.{number}", line=i, a=x, b=y, shared=bool(L['shared'][x]),
                                   geom=piece_geom(L, x, y)))
                number += 1
    return pieces


def unit_stations(S, members):
    """Stations of the member pieces, in line rank then station order, with the envelope of the members."""
    lines, pieces = S['lines'], S['pieces']
    members = sorted(members, key=lambda p: (lines[pieces[p]['line']]['rank'], pieces[p]['a']))
    cols = defaultdict(list)
    for p in members:
        P = pieces[p]
        L = lines[P['line']]
        k = np.arange(P['a'], P['b'])
        for name in ('xy', 't', 'deg', 'rc', 'valid'):
            cols[name].append(L[name][k])
        cols['line'].append(np.full(len(k), P['line']))
        cols['k'].append(k)
    st = {name: np.concatenate(v) for name, v in cols.items()}
    if len(members) > 1:
        st['lo'], st['hi'] = envelope(st['xy'], st['t'], [pieces[p]['geom'] for p in members])
    else:
        st['lo'] = st['hi'] = np.zeros(len(st['k']))
    return members, st


def corridor_samples(st, multi):
    """Indices of corridor samples: valid stations, each cross-section once (rules section 2)."""
    cand = np.flatnonzero(st['valid'])
    if not multi:
        return cand
    keep = []
    xy, t, lo, hi = st['xy'], st['t'], st['lo'], st['hi']
    n = normals(t)
    for c in cand:
        if keep:
            d = xy[keep] - xy[c]
            along = np.abs(d @ t[c])
            cross = d @ n[c]
            if np.any((along <= STEP / 2 + 1e-9) & (cross >= lo[c] - 1.0) & (cross <= hi[c] + 1.0)):
                continue
        keep.append(c)
    return np.asarray(keep, int)


def make_unit(S, members, kind, uid):
    members, st = unit_stations(S, members)
    width = float(np.max(st['hi'] - st['lo'])) if len(st['k']) else 0.0
    return dict(id=uid, kind=kind, pieces=members, lines=sorted({S['pieces'][p]['line'] for p in members}),
                st=st, width=width, samples=corridor_samples(st, len(members) > 1))


def structure(area, lines, group_m=GROUP_M, overlap_m=OVERLAP_M, duplicate_m=DUPLICATE_M):
    """Duplicates, shared stretches, pieces and units (single-line, automatic multi-line, open chains)."""
    for L in lines:
        add_stations(L, area)
    deduplicate(lines, duplicate_m)
    edges = link(lines, group_m, overlap_m)
    pieces = make_pieces(lines)
    S = dict(aid=area['aid'], lines=lines, pieces=pieces, group_m=group_m)
    parent = list(range(len(pieces)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, k, j, kj in edges:
        a, b = find(lines[i]['piece'][k]), find(lines[j]['piece'][kj])
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for p, P in enumerate(pieces):
        groups[find(p)].append(p)
    order = sorted(groups.values(), key=lambda g: min((lines[pieces[p]['line']]['rank'], pieces[p]['a']) for p in g))
    units, n_c, n_x = [], 0, 0
    for g in order:
        if len(g) == 1 and not pieces[g[0]]['shared']:
            units.append(make_unit(S, g, 'single', f'C{n_c:03d}'))
            n_c += 1
            continue
        u = make_unit(S, g, 'auto', None)
        if u['width'] <= group_m + 1e-9 and len(u['lines']) > 1:
            u['id'] = f'C{n_c:03d}'
            n_c += 1
        else:
            u.update(kind='chain', id=f'X{n_x:02d}')
            n_x += 1
        units.append(u)
    S['units'] = units
    assign(S, units)
    return S


def assign(S, units):
    """Unit index for every station: kept stations by piece, duplicates through the line they duplicate."""
    lines, pieces = S['lines'], S['pieces']
    piece_unit = np.full(len(pieces), -1)
    for n, u in enumerate(units):
        piece_unit[u['pieces']] = n
    for L in lines:
        L['unit'] = np.where(L['piece'] >= 0, piece_unit[np.maximum(L['piece'], 0)], -1)
    for L in lines:
        for k in np.flatnonzero(~L['kept']):
            i, kk, seen = L['dup_of'][k], k, 0
            point = shapely.points(L['xy'][kk])
            while True:
                M = lines[i]
                kk = int(station_index(M, shapely.line_locate_point(M['geom'], point)))
                if M['kept'][kk] or seen > len(lines):
                    break
                i, seen = M['dup_of'][kk], seen + 1
            L['unit'][k] = piece_unit[M['piece'][kk]] if M['kept'][kk] else -1
    parent = list(range(len(lines)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u in units:
        for i in u['lines'][1:]:
            parent[find(i)] = find(u['lines'][0])
    for i, L in enumerate(lines):
        for j in set(L['dup_of'][L['dup_of'] >= 0].tolist()):
            parent[find(i)] = find(j)
    roots = sorted({find(i) for i in range(len(lines))}, key=lambda r: min(
        lines[i]['rank'] for i in range(len(lines)) if find(i) == r))
    label = {r: f'S{n:02d}' for n, r in enumerate(roots)}
    for i, L in enumerate(lines):
        L['system'] = label[find(i)]
    for u in units:
        u['system'] = lines[u['lines'][0]]['system']


def resolve(S, decisions=None):
    """Apply the user's decisions on open chains. Undecided chains stay open (class U, left out of Part B)."""
    units = []
    for u in S['units']:
        if u['kind'] != 'chain':
            units.append(u)
            continue
        d = (decisions or {}).get(u['id'], {'decision': 'open'})
        ids = {S['pieces'][p]['id']: p for p in u['pieces']}
        if d['decision'] == 'open':
            units.append(dict(u, kind='open'))
        elif d['decision'] == 'group':
            units.append(make_unit(S, u['pieces'], 'user', u['id']))
        elif d['decision'] == 'split':
            groups = d.get('groups') or []
            flat = [x for g in groups for x in g]
            if sorted(flat) != sorted(ids) or any(not g for g in groups):
                raise ValueError(f"split of {S['aid']} {u['id']} must use each piece exactly once")
            for n, g in enumerate(groups):
                units.append(make_unit(S, [ids[x] for x in g], 'user', f"{u['id']}-{n}"))
        else:
            raise ValueError(f"unknown decision {d['decision']!r} for {S['aid']} {u['id']}")
    assign(S, units)
    return units


def zone(unit, S, reach):
    """Envelope plus reach on each side, as a polygon (cached per unit and reach)."""
    cache = S.setdefault('zones', {})
    key = (unit['id'], unit['kind'], reach)
    if key not in cache:
        cache[key] = _zone(unit, S, reach)
    return cache[key]


def _zone(unit, S, reach):
    members = [S['pieces'][p]['geom'] for p in unit['pieces']]
    parts = [g.buffer(reach) for g in members]
    st = unit['st']
    if len(members) > 1 and len(st['k']):
        segs = segments(st['xy'], st['t'], st['lo'] - reach, st['hi'] + reach)
        parts.extend(shapely.buffer(segs, 0.6 * STEP, cap_style='flat'))
    return shapely.union_all(parts)


def describe(S, units=None):
    """The reference-only record of lines, units and chains that groupings.json freezes."""
    units = S['units'] if units is None else units
    lines, pieces = S['lines'], S['pieces']
    return {
        'lines': [dict(id=L['id'], source=L['source'], source_id=L['source_id'], kv=L['kv'], feature=L['feature'],
                       part=L['part'], rank=L['rank'], length_m=round(L['geom'].length, 2),
                       duplicate_m=round(float((~L['kept']).sum()) * STEP, 1), system=L['system']) for L in lines],
        'corridors': [dict(id=u['id'], kind=u['kind'], system=u['system'], pieces=[pieces[p]['id'] for p in u['pieces']],
                           lines=[lines[i]['id'] for i in u['lines']], max_width_m=round(u['width'], 2))
                      for u in units if u['kind'] != 'chain'],
        'chains': [dict(id=u['id'], system=u['system'], pieces=[pieces[p]['id'] for p in u['pieces']],
                        lines=[lines[i]['id'] for i in u['lines']], max_width_m=round(u['width'], 2),
                        length_m=round(len(u['st']['k']) * STEP, 1), decision='open', groups=None)
                   for u in units if u['kind'] == 'chain'],
    }


# ---------- spans (rules section 5) ----------

def span_routes(aid):
    """Long >= 110 kV routes in a v5 area from OSM supports and finite VV validity (no outcomes)."""
    from subgrid import linked_corridors as lc, moss_las_eval as las
    a = next(x for x in load(MOSS_LAS / 'aois.json')['aois'] if x['aoi_id'] == aid)
    tower = next(t for t in load(MOSS_LAS / 'towers.json')['towers'] if t['aoi'] == aid)
    spans = las.osm_supports(a)[1]
    valid = np.isfinite(np.asarray([tower.get('vv_span_ends', []), tower.get('vv_span_mid', [])], float)).all(0)
    out = []
    for group in lc.hv_runs(spans, valid=valid):
        if len(group) >= lc.N_SPANS:
            g = [spans[i] for i in group]
            coords = np.array([g[0]['a']] + [s['b'] for s in g])
            out.append(dict(way=g[0]['way'], spans=g, coords=coords))
    return out


def positions(endpoints):
    """Both ends and the midpoint of each span: array (n, 3, 2), and the span direction."""
    a, b = endpoints[:, 0], endpoints[:, 1]
    u = b - a
    u = u / np.hypot(u[:, 0], u[:, 1])[:, None]
    return np.stack([a, (a + b) / 2, b], axis=1), u


def locate(S, xy, u):
    """Unit, oriented tangent and envelope of the mapped corridor at each position."""
    st = [(i, k) for i, L in enumerate(S['lines']) for k in range(len(L['s']))]
    tree = cKDTree(np.vstack([L['xy'] for L in S['lines']]))
    d, idx = tree.query(xy)
    unit = np.full(len(xy), -1)
    t = np.repeat(u, 1, axis=0).astype(float)
    for n, (dist, j) in enumerate(zip(d, idx)):
        i, k = st[j]
        if dist <= SNAP_M:
            L = S['lines'][i]
            unit[n] = L['unit'][k]
            t[n] = L['t'][k] * (1 if L['t'][k] @ u[n] >= 0 else -1)
    lo, hi = np.zeros(len(xy)), np.zeros(len(xy))
    for n_u in set(unit[unit >= 0].tolist()):
        m = unit == n_u
        uu = S['current'][n_u]
        lo[m], hi[m] = envelope(xy[m], t[m], [S['pieces'][p]['geom'] for p in uu['pieces']])
    return unit, t, angle(t), lo, hi


def zone_pixels(area, xy, t, lo, hi, reach):
    """Nearest pixel along each zone every 5 m: list of (rows, cols, all valid)."""
    out = []
    n = normals(t)
    for p, nn, a, b in zip(xy, n, lo - reach, hi + reach):
        o = np.linspace(a, b, int(math.ceil((b - a) / PIXEL_STEP)) + 1)
        rows, cols, ok = v4.xy_to_rc(p + o[:, None] * nn, area['transform'], area['shape'])
        good = bool(ok.all()) and bool(area['valid'][rows, cols].all())
        out.append((rows, cols, good))
    return out


def span_class(unresolved, a_hits, b1_hits, responses):
    """The first class that fits, in the order U, A, B1, B2, C2, C1, C0 (rules section 5)."""
    if unresolved:
        return 'U'
    if all(a_hits):
        return 'A'
    if all(b1_hits):
        return 'B1'
    n = int(sum(bool(r) for r in responses))
    return 'B2' if n == 3 else f'C{n}'


def decide(classes, shares, systems, assign_u=None):
    """Both decisions of rules section 7 for one set of spans.

    classes: real class per span; shares: per span a dict of shifted class shares, or None without shifts;
    systems: corridor system per span; assign_u: None, 'E' or 'N' (stability check).
    """
    n = len(classes)
    if not n:
        return dict(n=0, scoring='no spans', next='no spans')
    count = Counter(classes)
    A, U = count['A'], count['U']
    E = count['B1'] + count['B2']
    N = sum(count[c] for c in C_CLASSES)
    n_systems = {s for c, s in zip(classes, systems) if c in C_CLASSES}
    if assign_u == 'E':
        E, U = E + U, 0
    elif assign_u == 'N':
        N, U = N + U, 0
        n_systems |= {s for c, s in zip(classes, systems) if c == 'U'}
    have = [s for s in shares if s is not None]
    mean = (lambda keys: float(np.mean([sum(s.get(k, 0.0) for k in keys) for s in have]))) if have else (
        lambda keys: math.nan)
    expected_a = n * mean(['A'])
    shifted_n = mean(C_CLASSES)
    third, tenth = math.ceil(n / 3), math.floor(n / 10)
    if A - expected_a >= third:
        scoring = 'scoring explains a substantial part'
    elif A + U <= tenth:
        scoring = 'separate scoring explains little'
    else:
        scoring = 'unresolved'
    n_star = min(N / shifted_n if shifted_n and shifted_n > 0 else math.inf, n - A)
    e_star = n - A - U - n_star
    if E > N and e_star > n_star:
        nxt = 'work on extraction'
    elif N >= E and len(n_systems) >= PROBE_SYSTEMS:
        nxt = 'write rules for an exploratory feature probe'
    else:
        nxt = 'evidence insufficient: stop'
    return dict(n=n, A=A, U=U, E=E, N=N, expected_A=expected_a, A_minus_chance=A - expected_a,
                threshold_third=third, threshold_tenth=tenth, shifted_share_N=shifted_n,
                real_share_N=N / n if n else math.nan, N_star=n_star, E_star=e_star,
                class_C_systems=len(n_systems), scoring=scoring, next=nxt, spans_with_shifts=len(have))


def stability(classes, shares, systems, s3_classes, s3_shares):
    base = decide(classes, shares, systems)
    checks = {'S3': decide(s3_classes, s3_shares, systems), 'U to E': decide(classes, shares, systems, 'E'),
              'U to N': decide(classes, shares, systems, 'N')}
    for s in sorted(set(systems)):
        keep = [i for i, x in enumerate(systems) if x != s]
        checks[f'without {s}'] = decide([classes[i] for i in keep], [shares[i] for i in keep],
                                        [systems[i] for i in keep])
    unstable = {key: sorted(k for k, d in checks.items() if d[key] != base[key]) for key in ('scoring', 'next')}
    return dict(base=base, checks=checks, unstable=unstable,
                stable={k: not v for k, v in unstable.items()})


def shift_shares(shifted):
    """Equal weight per span: share of each class among the span's remaining shifts, or None."""
    if not shifted:
        return None
    c = Counter(shifted)
    return {k: v / len(shifted) for k, v in c.items()}


# ---------- reading and guards ----------

def install_guard(opened):
    """Stop prepare if it opens any detection, probability map or score."""
    root = str(ROOT)
    watched = (os.path.join(root, 'runs'), os.path.join(root, 'data'))

    def hook(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.path.abspath(os.fsdecode(args[0]))
        if not p.startswith(watched):
            return
        rel = p[len(root):]
        if rel.startswith('/runs/power-corridor-rescore'):
            opened.add(rel)
            return
        if any(f in rel for f in FORBIDDEN):
            raise PermissionError(f'prepare may not open {rel}')
        opened.add(rel)
    sys.addaudithook(hook)


def saved_segments(cohort, aid):
    c = COHORTS[cohort]
    by = defaultdict(list)
    for f in load(c['segments'] / f'{aid}_epsg3301.geojson')['features']:
        by[f['properties']['output']].append(shape(f['geometry']))
    return {name: by[key] for name, key in c['outputs'].items()}


def write_csv(path, rows):
    """Columns are every key found in any row, in order of first appearance; missing values are blank."""
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ['empty']
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------- prepare ----------

def offsets_etak_osm(S, cohort):
    """For each OSM hv station: distance across to the nearest parallel ETAK hv line, within 100 m."""
    etak = [L for L in S['lines'] if L['source'] == 'etak']
    rows = []
    for L in S['lines']:
        if L['source'] != 'osm' or not etak:
            continue
        best = np.full(len(L['s']), np.inf)
        for M in etak:
            d, _ = across(L, M['geom'], M, 100.0)
            best = np.fmin(best, d)
        for k in np.flatnonzero(np.isfinite(best)):
            rows.append(dict(cohort=cohort, aoi=S['aid'], osm_line=L['id'], osm_way=L['source_id'],
                             s_m=round(float(L['s'][k]), 1), distance_m=round(float(best[k]), 2), parallel=True))
    return rows


def shared_clearing(S, area):
    """Share of test_v5_03 long-route spans within 100 m of another hv line, before and after duplicates."""
    lines = S['lines']
    routes = span_routes(area['aid'])
    kept = [kept_geometry(L) for L in lines]
    tree = cKDTree(np.vstack([L['xy'] for L in lines]))
    index = [(i, k) for i, L in enumerate(lines) for k in range(len(L['s']))]
    records = []
    for r in routes:
        pos, u = positions(np.stack([r['coords'][:-1], r['coords'][1:]], axis=1))
        mid = pos[:, 1]
        pts = shapely.points(mid)
        own_osm = [i for i, L in enumerate(lines) if L['source'] == 'osm' and L['source_id'] == str(r['way'])]
        _, idx = tree.query(mid)
        for n in range(len(mid)):
            i, k = index[idx[n]]
            physical = i if lines[i]['kept'][k] else int(lines[i]['dup_of'][k])
            before = min((pts[n].distance(L['geom']) for j, L in enumerate(lines) if j not in own_osm), default=np.inf)
            after, after_par = np.inf, np.inf
            for j, L in enumerate(lines):
                if j in own_osm or j == physical:
                    continue
                kg = kept[j]
                if kg is None:
                    continue
                d, b = near_line(shapely.points([mid[n]]), angle(u[n:n + 1]), L, kg)
                after = min(after, float(d[0]))
                if b[0] <= PARALLEL_DEG:
                    after_par = min(after_par, float(d[0]))
            records.append(dict(way=r['way'], span=n, before_m=before, after_m=after, after_parallel_m=after_par))
    out = {'n_spans': len(records), 'routes': len(routes)}
    for key in ('before_m', 'after_m', 'after_parallel_m'):
        within = [x[key] <= 100 for x in records]
        out[key.replace('_m', '_within_100m')] = int(sum(within))
        out[key.replace('_m', '_share')] = sum(within) / len(within) if within else None
        out[key.replace('_m', '_by_route')] = {
            str(w): sum(x[key] <= 100 for x in records if x['way'] == w) / sum(x['way'] == w for x in records)
            for w in sorted({x['way'] for x in records})}
    return out, records


GREY, BLUE, ORANGE, AQUA, INK, FAINT = '#8a8a8a', '#257de0', '#f47230', '#00b894', '#191919', '#d9d9d9'


def draw_area(S, area, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    x0, y0, x1, y1 = area['bounds']
    fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    t = area['transform']
    inv = ~area['valid']
    if inv.any():
        ax.imshow(np.where(inv, 1.0, np.nan), extent=(t[2], t[2] + t[0] * area['shape'][1],
                                                     t[5] + t[4] * area['shape'][0], t[5]),
                  cmap='Greys', vmin=0, vmax=3, interpolation='nearest', zorder=0)
    for L in S['lines']:
        c = shapely.get_coordinates(L['geom'])
        ax.plot(c[:, 0], c[:, 1], color=GREY, lw=0.6, ls=(0, (1, 2)), zorder=1)
    for u in S['units']:
        color, lw, z = {'single': (GREY, 1.0, 2), 'auto': (BLUE, 1.8, 3), 'chain': (ORANGE, 2.2, 4)}[u['kind']]
        for p in u['pieces']:
            c = shapely.get_coordinates(S['pieces'][p]['geom'])
            ax.plot(c[:, 0], c[:, 1], color=color, lw=lw, solid_capstyle='butt', zorder=z)
        if u['kind'] != 'single':
            m = u['st']['xy'][len(u['st']['xy']) // 2]
            ax.annotate(u['id'], m, xytext=(4, 4), textcoords='offset points', fontsize=7, color=INK, zorder=6)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK, lw=0.6)
    ax.set_xlim(x0 - 200, x1 + 200)
    ax.set_ylim(y0 - 200, y1 + 200)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=7, colors='#666666')
    ax.set_xlabel('EPSG:3301 easting (m)', fontsize=8, color='#666666')
    ax.set_ylabel('northing (m)', fontsize=8, color='#666666')
    n_auto = sum(u['kind'] == 'auto' for u in S['units'])
    n_chain = sum(u['kind'] == 'chain' for u in S['units'])
    ax.set_title(f"{S['aid']}: {len(S['lines'])} mapped >= 110 kV lines, {n_auto} multi-line corridors, "
                 f"{n_chain} open chains", fontsize=9, color=INK, loc='left')
    ax.legend(handles=[Line2D([], [], color=GREY, lw=1.0, label='single-line corridor'),
                       Line2D([], [], color=BLUE, lw=1.8, label='multi-line corridor (automatic)'),
                       Line2D([], [], color=ORANGE, lw=2.2, label='open chain: your decision'),
                       Line2D([], [], color=GREY, lw=0.6, ls=(0, (1, 2)), label='duplicate copy (dropped)')],
              loc='lower left', fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chain_profile(S, u):
    """Offsets of every chain piece across the transects of the highest-ranked line in the chain."""
    lines, pieces = S['lines'], S['pieces']
    first = min(u['lines'], key=lambda i: lines[i]['rank'])
    own = [p for p in u['pieces'] if pieces[p]['line'] == first]
    k = np.concatenate([np.arange(pieces[p]['a'], pieces[p]['b']) for p in own])
    L = lines[first]
    xy, t = L['xy'][k], L['t'][k]
    out = {}
    for p in u['pieces']:
        lo, hi = envelope(xy, t, [pieces[p]['geom']])
        off = np.where(lo < 0, lo, hi)
        if pieces[p]['line'] != first:
            off[(lo == 0) & (hi == 0)] = np.nan       # no crossing on this transect
        out[pieces[p]['id']] = off
    return L['s'][k], out, L['id']


def draw_chain(S, u, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = [BLUE, ORANGE, AQUA]
    geoms = [S['pieces'][p]['geom'] for p in u['pieces']]
    x0, y0, x1, y1 = shapely.union_all(geoms).bounds
    pad = max(300.0, 0.05 * max(x1 - x0, y1 - y0))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 10), dpi=130, gridspec_kw={'height_ratios': [3, 2]})
    for L in S['lines']:
        c = shapely.get_coordinates(L['geom'])
        ax.plot(c[:, 0], c[:, 1], color=FAINT, lw=1.0, zorder=1)
    line_ids = sorted({S['pieces'][p]['line'] for p in u['pieces']}, key=lambda i: S['lines'][i]['rank'])
    color = {i: (colors[n] if n < 3 else GREY) for n, i in enumerate(line_ids)}
    for p in u['pieces']:
        P = S['pieces'][p]
        c = shapely.get_coordinates(P['geom'])
        ax.plot(c[:, 0], c[:, 1], color=color[P['line']], lw=1.6, zorder=3)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=7, colors='#666666')
    ax.set_title(f"{S['aid']} {u['id']}: {len(line_ids)} lines, widest cross-section {u['width']:.0f} m "
                 f"(limit {S['group_m']:.0f} m)", fontsize=9, color=INK, loc='left')
    s, prof, ref_id = chain_profile(S, u)
    for pid, off in prof.items():
        L = S['lines'][S['pieces'][[q for q in u['pieces'] if S['pieces'][q]['id'] == pid][0]]['line']]
        bx.plot(s / 1000, off, color=color[[i for i in line_ids if S['lines'][i]['id'] == L['id']][0]], lw=1.4,
                label=f"{pid} ({L['source'].upper()} {L['source_id']}, {L['kv']:.0f} kV)")
    for y in (-S['group_m'], S['group_m']):
        bx.axhline(y, color=GREY, lw=0.8, ls='--')
    bx.set_xlabel(f'distance along {ref_id} (km)', fontsize=8)
    bx.set_ylabel(f'offset across {ref_id} (m, left positive)', fontsize=8)
    bx.tick_params(labelsize=7, colors='#666666')
    bx.legend(fontsize=7, frameon=False, loc='best')
    for side in ('top', 'right'):
        bx.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_offsets(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.array([r['distance_m'] for r in rows if r['parallel']])
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.hist(d, bins=np.arange(0, 101, 1), color=BLUE, edgecolor='white', linewidth=0.5)
    ax.axvline(DUPLICATE_M, color=INK, lw=1, ls='--')
    ax.annotate(f'duplicate limit {DUPLICATE_M:.0f} m', (DUPLICATE_M, ax.get_ylim()[1] * 0.9), xytext=(4, 0),
                textcoords='offset points', fontsize=8, color=INK)
    ax.set_xlabel('distance from an OSM >= 110 kV sample to the nearest parallel ETAK >= 110 kV line (m)', fontsize=8)
    ax.set_ylabel('10 m samples', fontsize=8)
    ax.set_title(f'ETAK-OSM offsets, all 18 areas: {len(d):,} parallel samples within 100 m, '
                 f'{int((d <= DUPLICATE_M).sum()):,} within {DUPLICATE_M:.0f} m', fontsize=9, loc='left')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


INSPECTION_README = """# Inspection of the mapped corridors

These files show mapped >= 110 kV reference lines only: no detections, probabilities or scores.

- `maps/<area>.png`: grey lines are single-line corridors, blue lines are multi-line corridors grouped
  automatically (lines within {group:.0f} m of each other for at least {overlap:.0f} m, and the outermost within
  {group:.0f} m), orange lines are open chains, dotted grey are duplicate copies dropped (within {dup:.0f} m).
- `chains/<area>_<chain>.png`: each open chain with its piece IDs.
- `etak_osm_offsets.png` and `etak_osm_offsets.csv`: the ETAK-OSM offsets behind the {dup:.0f} m duplicate limit.
- `shared_clearing.json`: the `test_v5_03` shared-clearing figure, before and after removing duplicates.

## Your decisions

Edit `groupings.json`. For each entry under `areas.<area>.chains`, set `decision` to one of:

- `"open"`: leave it unresolved. Its spans are class U in Part A, and Part B leaves it out.
- `"group"`: treat all its pieces as one corridor.
- `"split"`: set `groups` to a list of piece-ID lists, for example `[["L003.1", "L004.0"], ["L005.0"]]`.
  Each piece must appear exactly once.

Do not change anything else in the file: `score` rebuilds the automatic corridors and stops if they differ.
Then freeze: record the SHA-256 of `groupings.json` and of the rules file in
`tasks/power-corridor-rescore-protocol.json` and commit it.
"""


def prepare(a):
    out = a.out
    opened = set()
    install_guard(opened)
    out.mkdir(parents=True, exist_ok=False)
    for sub in ('maps', 'chains'):
        (out / sub).mkdir()
    t0 = time.monotonic()
    rules_sha = sha(RULES)
    if rules_sha != RULES_APPROVED_SHA256:
        raise ValueError('the rules file differs from the approved version')
    groupings = {'rules_sha256': rules_sha, 'created_utc': now(), 'revision': commit(), 'source_sha256': sha(__file__),
                 'values': dict(duplicate_m=DUPLICATE_M, group_m=GROUP_M, overlap_m=OVERLAP_M,
                                parallel_deg=PARALLEL_DEG, step_m=STEP), 'areas': {}}
    corridor_features, chain_features, offset_rows, summary = [], [], [], {}
    shared = None
    for cohort in COHORTS:
        for entry in area_entries(cohort):
            area = reference_area(cohort, entry)
            lines = hv_lines(area)
            S = structure(area, lines)
            refs = v4.ref_samples(area)[1]
            mine = np.vstack([L['rc'][L['valid']] for L in lines]) if lines else np.zeros((0, 2), int)
            if not np.array_equal(refs, mine):
                raise ValueError(f"hv samples differ from linear_v4.ref_samples in {area['aid']}")
            aid = area['aid']
            groupings['areas'][aid] = dict(cohort=cohort, **describe(S))
            for u in S['units']:
                for p in u['pieces']:
                    P = S['pieces'][p]
                    L = lines[P['line']]
                    f = {'type': 'Feature', 'geometry': mapping(P['geom']),
                         'properties': dict(aoi=aid, unit=u['id'], kind=u['kind'], system=u['system'], piece=P['id'],
                                            line=L['id'], source=L['source'], source_id=L['source_id'], kv=L['kv'])}
                    (chain_features if u['kind'] == 'chain' else corridor_features).append(f)
                if u['kind'] == 'chain':
                    draw_chain(S, u, out / 'chains' / f"{aid}_{u['id']}.png")
            for L in lines:
                for x, y in runs_of(~L['kept']):
                    corridor_features.append({'type': 'Feature', 'geometry': mapping(piece_geom(L, x, y)),
                                              'properties': dict(aoi=aid, unit=None, kind='duplicate',
                                                                 line=L['id'], source=L['source'],
                                                                 source_id=L['source_id'], kv=L['kv'])})
            offset_rows += offsets_etak_osm(S, cohort)
            draw_area(S, area, out / 'maps' / f'{aid}.png')
            if aid == 'test_v5_03':
                shared, shared_rows = shared_clearing(S, area)
            n_valid = sum(int(L['valid'].sum()) for L in lines)
            n_kept = sum(int((L['valid'] & L['kept']).sum()) for L in lines)
            summary[aid] = dict(cohort=cohort, hv_lines=len(lines), hv_samples=n_valid,
                                hv_samples_after_duplicates=n_kept,
                                corridors=sum(u['kind'] in ('single', 'auto') for u in S['units']),
                                multi_line=sum(u['kind'] == 'auto' for u in S['units']),
                                chains=[u['id'] for u in S['units'] if u['kind'] == 'chain'],
                                systems=len({L['system'] for L in lines}))
            print(now(), aid, {k: v for k, v in summary[aid].items() if k != 'cohort'}, flush=True)
    save(out / 'corridors.geojson', {'type': 'FeatureCollection', 'features': corridor_features})
    save(out / 'open_chains.geojson', {'type': 'FeatureCollection', 'features': chain_features})
    write_csv(out / 'etak_osm_offsets.csv', offset_rows)
    draw_offsets(offset_rows, out / 'etak_osm_offsets.png')
    save(out / 'shared_clearing.json', dict(shared, spans=shared_rows))
    save(out / 'groupings.json', groupings)
    (out / 'README.md').write_text(INSPECTION_README.format(group=GROUP_M, overlap=OVERLAP_M, dup=DUPLICATE_M))
    d = np.array([r['distance_m'] for r in offset_rows if r['parallel']])
    record = dict(created_utc=now(), python=platform.python_version(), revision=commit(), source_sha256=sha(__file__),
                  rules_sha256=rules_sha, areas=summary,
                  etak_osm_offsets=dict(parallel_samples=int(len(d)), within_duplicate_limit=int((d <= DUPLICATE_M).sum()),
                                        quantiles_m={q: float(np.quantile(d, q)) for q in (0.5, 0.9, 0.95, 0.99)}
                                        if len(d) else {}),
                  shared_clearing={k: v for k, v in shared.items()},
                  spans_sha256=sha_spans(shared_rows),
                  opened_files=sorted(opened), elapsed_s=round(time.monotonic() - t0, 1))
    save(out / 'prepare.json', record)
    hashes = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out / 'prepare.sha256.json', hashes)
    print('shared clearing', {k: v for k, v in shared.items() if not k.endswith('_route')})
    print('open chains', {k: v['chains'] for k, v in summary.items() if v['chains']})


def sha_spans(rows):
    import hashlib
    text = '\n'.join(f"{r['way']},{r['span']}" for r in rows)
    return hashlib.sha256(text.encode()).hexdigest()


# ---------- check ----------

def expect(name, got, want):
    if got != want:
        raise CheckFailed(f'{name}: got {got}, expected {want}')


def counts_for(cohort, output_key):
    from subgrid.power_hv import counts
    rows = {}
    for entry in area_entries(cohort):
        area = scoring_area(cohort, entry)
        feats = load(COHORTS[cohort]['segments'] / f"{area['aid']}_epsg3301.geojson")['features']
        segs = [{'geom': shape(f['geometry'])} for f in feats if f['properties']['output'] == output_key]
        rows[area['aid']] = counts(area, segs)
    return rows


def span_outcomes():
    """Replay subgrid.power_span_trace.run without writing, and compare with the saved trace."""
    from subgrid import moss_las_eval as las
    from subgrid.power_span_trace import trace
    from subgrid.power_spans import runs
    with (CACHED / 'paths' / 'spans.csv').open() as f:
        prev = [r for r in csv.DictReader(f) if r['split'] == 'test_v5']
    with (CACHED / 'paths' / 'span_trace.csv').open() as f:
        saved = list(csv.DictReader(f))
    groups = list(runs(load(las.OUT / 'aois.json')['aois']))
    rows = []
    for it in v5.load_test_items():
        aid = it['aid']
        area_rows = [r for r in prev if r['aoi'] == aid]
        coords = np.vstack([np.stack((xy[:-1], xy[1:]), axis=1) for a, _, xy in groups if a['aoi_id'] == aid])
        if not np.allclose([[float(r['x']), float(r['y'])] for r in area_rows], coords.mean(1), atol=1e-6, rtol=0):
            raise CheckFailed(f'different span order in {aid}')
        audit = trace(it, coords, CACHED / 'comparison')
        for i, r in enumerate(area_rows):
            if bool(int(r['all_points'])) != audit['strict_las'][i]:
                raise CheckFailed('saved fragments disagree with extracted LAS coverage')
            if int(r['shortlist']):
                reason = 'selected'
            elif int(r['linked']):
                reason = 'ranking'
            elif audit['strict_las'][i]:
                reason = 'disconnected'
            elif audit['pre_nfa'][i]:
                reason = 'strict_nfa'
            else:
                reason = 'extraction'
            rows.append(dict(aoi=aid, group=r['group'], way=r['way'], node_a=r['node_a'], node_b=r['node_b'],
                             outcome=reason, union=bool(audit['union'][i]), endpoints=coords[i]))
    if len(rows) != len(saved) or any(
            (r['aoi'], r['way'], r['node_a'], r['node_b'], r['outcome'], str(r['union']))
            != (s['aoi'], s['way'], s['node_a'], s['node_b'], s['outcome'], s['union']) for r, s in zip(rows, saved)):
        raise CheckFailed('span outcomes differ from the saved span trace')
    return rows


def run_checks(run):
    values = {}
    loader = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_power_corridor_rescore.py',
                                                 top_level_dir=str(ROOT / 'tests'))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(loader)
    values['synthetic_tests'] = dict(run=result.testsRun, failures=len(result.failures), errors=len(result.errors))
    if not result.wasSuccessful() or not result.testsRun:
        raise CheckFailed(f"synthetic tests failed: {values['synthetic_tests']}")
    print(f"1. synthetic tests: {result.testsRun} passed")

    rows = counts_for('v5_test', 'v5_stageB_power@p0.5')
    got = {k: sum(r[k] for r in rows.values()) for k in ('hit_hv', 'n_hv')}
    expect('v5 on the v5 areas', got, EXPECTED['v5_on_v5'])
    values['v5_on_v5'] = got
    print(f"2. v5 on the v5 areas: {got['hit_hv']:,} of {got['n_hv']:,} hv samples")

    from subgrid.power_hv import metrics
    for name, cohort, key in (('v6', 'v6_fresh', 'v6'), ('v7', 'v7_fresh', 'v7')):
        rows = counts_for(cohort, key)
        saved = load(COHORTS[cohort]['results'])['per_area'][key]
        for aid, r in rows.items():
            for k in ('hit_hv', 'n_hv', 'det_hv', 'n_det'):
                expect(f'{name} {aid} {k}', r[k], saved[aid][k])
        m = metrics(list(rows.values()))
        got = {'C_hv': round(m['C_hv'], 3), 'K_hv': round(m['K_hv'], 3)}
        if name == 'v6':
            got['n_hv'] = m['n_hv']
        expect(name, got, EXPECTED[name])
        values[name] = dict(got, per_area_counts_match_results_json=True)
        extra = f"{got['n_hv']:,} hv samples, " if name == 'v6' else ''
        print(f"   {name} on the {name} areas: {extra}C {got['C_hv']:.3f}, K {got['K_hv']:.3f}")

    spans = span_outcomes()
    long = [r for r in spans if r['group'] == 'long']
    c = Counter(r['outcome'] for r in long)
    got = dict(n=len(long), **{k: c[k] for k in ('extraction', 'strict_nfa', 'disconnected', 'ranking', 'selected')})
    expect('span trace', got, EXPECTED['span_trace'])
    c3 = [r for r in long if r['aoi'] == 'test_v5_03']
    got3 = {'n': len(c3), 'extraction': sum(r['outcome'] == 'extraction' for r in c3)}
    expect('test_v5_03', got3, EXPECTED['test_v5_03'])
    wider = sum(r['union'] for r in long if r['outcome'] == 'extraction')
    expect('wider candidates', wider, EXPECTED['wider_candidates_among_extraction'])
    values.update(span_trace=got, test_v5_03=got3, wider_candidates_among_extraction=wider)
    print(f"3. span trace: {got['extraction']} / {got['strict_nfa']} / {got['disconnected']} / {got['ranking']} / "
          f"{got['selected']} of {got['n']}; {got3['extraction']} of {got3['n']} missing in test_v5_03; "
          f"{wider} of {got['extraction']} reached by the wider candidates")

    prep = run / 'prepare.json'
    if prep.exists():
        routes = span_routes('test_v5_03')
        mine = sorted((str(r['way']), len(r['spans'])) for r in routes)
        theirs = Counter(r['way'] for r in c3)
        expect('test_v5_03 routes used by prepare', mine, sorted(theirs.items()))
        values['prepare_routes_match_span_trace'] = True
    return values


def check(a):
    run = a.run
    if not run.is_dir():
        raise SystemExit(f'{run} does not exist: run prepare first')
    path = run / 'check.json'
    if path.exists() and load(path).get('passed'):
        raise SystemExit('check has already passed for this run')
    record = dict(started_utc=now(), python=platform.python_version(), revision=commit(), source_sha256=sha(__file__),
                  rules_sha256=sha(RULES))
    try:
        record['values'] = run_checks(run)
        record['passed'] = True
    except CheckFailed as e:
        record.update(passed=False, failure=str(e))
        save(path, record)
        print('CHECK FAILED:', e)
        raise SystemExit(1)
    record['finished_utc'] = now()
    save(path, record)
    print('check passed')


# ---------- score ----------

def gate(run):
    """Refuse to score unless check passed and the rules and groupings match the frozen protocol."""
    chk = run / 'check.json'
    if not chk.exists() or not load(chk).get('passed'):
        raise SystemExit('check has not passed for this run')
    if load(chk)['source_sha256'] != sha(__file__):
        raise SystemExit('this source file changed after check passed')
    if not PROTOCOL.exists():
        raise SystemExit(f'{PROTOCOL.relative_to(ROOT)} does not exist: the rules and groupings are not frozen')
    P = load(PROTOCOL)
    if sha(RULES) != P.get('rules_sha256') or sha(RULES) != RULES_APPROVED_SHA256:
        raise SystemExit('the rules file differs from the frozen hash')
    if sha(run / 'groupings.json') != P.get('groupings_sha256'):
        raise SystemExit('groupings.json differs from the frozen hash')
    if (run / 'score').exists():
        raise SystemExit('score has already run for this run folder')
    return P


def frozen_structure(cohort, entry, groupings, group_m=GROUP_M):
    area = scoring_area(cohort, entry)
    lines = hv_lines(area)
    S = structure(area, lines, group_m=group_m)
    if group_m == GROUP_M:
        saved = groupings['areas'][area['aid']]
        mine = describe(S)
        strip = lambda chains: [{k: v for k, v in c.items() if k not in ('decision', 'groups')} for c in chains]
        if mine['lines'] != saved['lines'] or mine['corridors'] != saved['corridors'] or (
                strip(mine['chains']) != strip(saved['chains'])):
            raise SystemExit(f"automatic groupings for {area['aid']} differ from groupings.json")
        decisions = {c['id']: c for c in saved['chains']}
    else:
        decisions = None
    S['current'] = resolve(S, decisions)
    return area, S


def distance_raster(area, geoms):
    """As power_metrics.hits: all-touched 10 m raster and Euclidean distance in metres."""
    grid = v4.rasterise_lines(geoms, area) if geoms else np.zeros(area['shape'], bool)
    return ndimage.distance_transform_edt(~grid) * RES if grid.any() else np.full(area['shape'], np.inf)


def reference_set(S, variant):
    """Reference samples of a variant: xy, t, deg, rc, lo, hi and unit index."""
    units = S['current']
    open_ = np.array([u['kind'] == 'open' for u in units] + [False])
    cols = defaultdict(list)
    if not variant['corridors']:
        for L in S['lines']:
            m = L['valid'].copy()
            if variant['dedupe']:
                m &= L['kept']
            if variant['exclude']:
                m &= ~open_[L['unit']]
            for name in ('xy', 't', 'deg', 'rc'):
                cols[name].append(L[name][m])
            cols['unit'].append(L['unit'][m])
    else:
        for n, u in enumerate(units):
            if u['kind'] == 'open':
                continue
            k = u['samples']
            for name in ('xy', 't', 'deg', 'rc', 'lo', 'hi'):
                cols[name].append(u['st'][name][k])
            cols['unit'].append(np.full(len(k), n))
    out = {k: np.concatenate(v) if v else np.zeros((0, 2) if k in ('xy', 't', 'rc') else 0) for k, v in cols.items()}
    for k in ('xy', 't', 'deg', 'rc', 'unit'):
        out.setdefault(k, np.zeros((0, 2) if k in ('xy', 't', 'rc') else 0))
    if 'lo' not in out:
        out['lo'] = out['hi'] = np.zeros(len(out['deg']))
    return out


def detection_samples(geoms):
    xy, deg = [], []
    for g in geoms:
        if g.length < RES:
            continue
        s = np.arange(RES / 2, g.length, RES)
        xy.append(shapely.get_coordinates(shapely.line_interpolate_point(g, s)))
        deg.append(angle(tangents(g, s)))
    return (np.vstack(xy), np.concatenate(deg)) if xy else (np.zeros((0, 2)), np.zeros(0))


def other_ratio(area, xy):
    """Smallest distance-to-tolerance ratio over positive classes other than >= 110 kV (inf where none)."""
    rows, cols, ok = v4.xy_to_rc(xy, area['transform'], area['shape'])
    best = np.full(len(xy), np.inf)
    for c in v4.CLASSES:
        if c == 1:
            continue
        d = np.full(len(xy), np.inf)
        d[ok] = area['d'][c][rows[ok], cols[ok]]
        best = np.minimum(best, d / v4.TOL[c])
    return best


def chance(S, area, ref, variant, hit_fn, power_tree):
    """Hit rate on shifted copies, each sample weighted equally over its remaining shifts."""
    T = variant['T']
    if not len(ref['deg']):
        return dict(chance_hit=0.0, chance_n=0, positions=0, positions_kept=0, unreliable=[])
    n = normals(ref['t'])
    hits = np.zeros(len(ref['deg']))
    kept = np.zeros(len(ref['deg']), int)
    for delta in SHIFTS:
        xy = ref['xy'] + n * delta
        rows, cols, ok = v4.xy_to_rc(xy, area['transform'], area['shape'])
        good = ok.copy()
        good[ok] = area['valid'][rows[ok], cols[ok]]
        zones = segments(xy, ref['t'], ref['lo'] - T, ref['hi'] + T)
        near, _ = power_tree.query(zones, predicate='dwithin', distance=EXCLUDE_M)
        good[near] = False
        h = hit_fn(xy, good)
        hits += h & good
        kept += good
    with_shift = kept > 0
    per_unit = defaultdict(lambda: [0, 0])
    for u, k in zip(ref['unit'], kept):
        per_unit[int(u)][0] += int(k)
        per_unit[int(u)][1] += len(SHIFTS)
    unreliable = sorted(S['current'][u]['id'] for u, (k, tot) in per_unit.items() if u >= 0 and k < tot / 2)
    return dict(chance_hit=float(np.sum(hits[with_shift] / kept[with_shift])), chance_n=int(with_shift.sum()),
                positions=int(len(SHIFTS) * len(kept)), positions_kept=int(kept.sum()), unreliable=unreliable)


def score_variant(S, area, geoms, variant, det, power_tree, with_chance=True):
    """C, K and chance counts for one output in one area under one variant."""
    from subgrid.power_hv import counts
    T = variant['T']
    ref = reference_set(S, variant)
    arr = np.asarray(geoms, dtype=object)
    tree = shapely.STRtree(arr) if len(arr) else None
    if variant['method'] == 'raster':
        D = distance_raster(area, list(geoms))

        def hit_fn(xy, good):
            rows, cols, ok = v4.xy_to_rc(xy, area['transform'], area['shape'])
            h = np.zeros(len(xy), bool)
            h[ok] = D[rows[ok], cols[ok]] <= v4.TOL[1]
            return h & good
    else:
        def hit_fn(xy, good):
            h = np.zeros(len(xy), bool)
            if tree is not None and good.any():
                h[good] = transect_hits(xy[good], ref['t'][good], ref['deg'][good], ref['lo'][good], ref['hi'][good],
                                        T, arr, tree, variant['direction'])
            return h
    if not len(ref['deg']):
        hit = np.zeros(0, bool)
    elif variant['method'] == 'raster':
        hit = D[ref['rc'][:, 0], ref['rc'][:, 1]] <= v4.TOL[1]
    else:
        hit = hit_fn(ref['xy'], np.ones(len(ref['deg']), bool))
    # detections
    lab, inside, dxy, ddeg = det['lab'], det['inside'], det['xy'], det['deg']
    excluded = det['excluded'][T] if variant['exclude'] else np.zeros(len(lab), bool)
    denom = inside & ~excluded
    if variant['method'] == 'raster':
        num = denom & (lab == 1)
    else:
        near = det['d_hv'] <= NEAR_HV_M
        prior = near & (det['d_hv'] / NEAR_HV_M <= det['other'])
        far = ~near & ~(det['other'] <= 1)
        if not variant['corridors']:
            num = denom & prior
        else:
            zone_ok = det['in_zone_dir' if variant['direction'] else 'in_zone'][T]
            num = denom & zone_ok & (prior | far)
    out = dict(n_ref=int(len(hit)), hit=int(hit.sum()), n_det=int(denom.sum()), det_hit=int(num.sum()))
    if variant is VARIANTS['S0']:
        c = counts(area, [{'geom': g} for g in geoms])
        if (c['hit_hv'], c['n_hv'], c['det_hv'], c['n_det']) != (out['hit'], out['n_ref'], out['det_hit'], out['n_det']):
            raise ValueError(f"S0 differs from power_hv.counts in {area['aid']}")
    if with_chance:
        out.update(chance(S, area, ref, variant, hit_fn, power_tree))
    return out


def detection_context(S, area, geoms, power_lines):
    """Per detection sample: class label, validity, distances, open-chain exclusion and corridor zones."""
    xy, deg = detection_samples(geoms)
    lab, inside = v4.sample_class(area, xy) if len(xy) else (np.zeros(0, int), np.zeros(0, bool))
    hv = [shape(f['geometry']) for f in area['ref'] if f['properties']['cls'] == 1]
    pts = shapely.points(xy) if len(xy) else np.zeros(0, dtype=object)
    d_hv = shapely.distance(pts, shapely.union_all(hv)) if hv and len(xy) else np.full(len(xy), np.inf)
    det = dict(xy=xy, deg=deg, lab=lab, inside=inside, d_hv=d_hv, other=other_ratio(area, xy) if len(xy) else
               np.zeros(0), excluded={}, in_zone={}, in_zone_dir={})
    for T in (T_PRIMARY, T_WIDE):
        exc, inz, ind = (np.zeros(len(xy), bool) for _ in range(3))
        for u in S['current']:
            if not len(xy):
                break
            z = zone(u, S, T)
            m = shapely.contains_xy(z, xy[:, 0], xy[:, 1])
            if u['kind'] == 'open':
                exc |= m
                continue
            inz |= m
            if m.any():
                _, j = cKDTree(u['st']['xy']).query(xy[m])
                ok = np.zeros(len(xy), bool)
                ok[np.flatnonzero(m)] = parallel(deg[m], u['st']['deg'][j])
                ind |= ok
        det['excluded'][T], det['in_zone'][T], det['in_zone_dir'][T] = exc, inz, ind
    return det


def pool(rows):
    t = Counter()
    unreliable = []
    for r in rows:
        unreliable += r.get('unreliable', [])
        t.update({k: v for k, v in r.items() if isinstance(v, (int, float))})
    C = t['hit'] / t['n_ref'] if t['n_ref'] else None
    K = t['det_hit'] / t['n_det'] if t['n_det'] else None
    F = None if C is None or K is None else (2 * C * K / (C + K) if C + K else 0.0)
    return dict(C=C, K=K, F=F, chance_C=t['chance_hit'] / t['chance_n'] if t['chance_n'] else None,
                detected_per_hit_km=t['det_hit'] / t['hit'] if t['hit'] else None,
                positions_kept_share=t['positions_kept'] / t['positions'] if t['positions'] else None,
                unreliable_corridors=len(unreliable), **{k: t[k] for k in sorted(t)})


def part_b(structures, variants, with_chance=True):
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))   # variant -> cohort -> output -> aid
    open_km = {}
    for (cohort, aid), (area, S) in structures.items():
        outputs = saved_segments(cohort, aid)
        power = [shape(f['geometry']) for f in area['ref'] if f['properties']['cls'] in (1, 2)]
        power_tree = shapely.STRtree(power)
        open_km[aid] = sum(len(u['st']['k']) for u in S['current'] if u['kind'] == 'open') * STEP / 1000
        for name, geoms in outputs.items():
            det = detection_context(S, area, geoms, power)
            for vname, variant in variants.items():
                r = score_variant(S, area, geoms, variant, det, power_tree, with_chance)
                per[vname][cohort][name][aid] = r
        print(now(), 'Part B', aid, flush=True)
    pooled = {v: {c: {o: pool(rows.values()) for o, rows in outs.items()} for c, outs in cs.items()}
              for v, cs in per.items()}
    order = {v: {c: sorted(outs, key=lambda o: -(outs[o]['F'] or 0)) for c, outs in cs.items()}
             for v, cs in pooled.items()}
    changed = {v: {c: order[v][c] != order['S0'][c] for c in order[v]} for v in order} if 'S0' in order else {}
    return dict(per_area=per, pooled=pooled, method_order=order, order_changes_from_S0=changed,
                open_chain_km=open_km)


def classify_spans(S, area, maps, las_lines, union, spans, T):
    """Part A classes, positions, offsets and shifted classes for the given spans of one area."""
    pos, u = positions(np.stack([s['endpoints'] for s in spans])) if spans else (np.zeros((0, 3, 2)), None)
    if not spans:
        return []
    xy = pos.reshape(-1, 2)
    uu = np.repeat(u, 3, axis=0)
    unit, t, deg, lo, hi = locate(S, xy, uu)
    arrays = {k: np.asarray(v, dtype=object) for k, v in (('las', las_lines), ('union', union))}
    trees = {k: shapely.STRtree(v) for k, v in arrays.items()}
    power = [shape(f['geometry']) for f in area['ref'] if f['properties']['cls'] in (1, 2)]
    power_tree = shapely.STRtree(power)
    names = ('LAS', 'P_v4', 'power U-Net')

    def evaluate(p):
        hits = {k: transect_hits(p, t, deg, lo, hi, T, arrays[k], trees[k], True) for k in arrays}
        px = zone_pixels(area, p, t, lo, hi, T)
        resp = np.zeros((len(p), 3), bool)
        for n, (rows, cols, good) in enumerate(px):
            ok = (rows >= 0) & (rows < area['shape'][0]) & (cols >= 0) & (cols < area['shape'][1])
            for m, arr in enumerate(maps):
                vals = arr[rows[ok], cols[ok]]
                resp[n, m] = bool(np.nanmax(vals) >= RESPONSE) if len(vals) and np.isfinite(vals).any() else False
        return hits, np.array([g for *_, g in px]), resp

    hits, good, resp = evaluate(xy)
    off = {k: parallel_offsets(xy, t, deg, arrays[k], trees[k]) for k in arrays}
    nrm = normals(t)
    shifted = [[] for _ in spans]
    for delta in SHIFTS:
        p = xy + nrm * delta
        h, g, r = evaluate(p)
        near, _ = power_tree.query(segments(p, t, lo - T, hi + T), predicate='dwithin', distance=EXCLUDE_M)
        g = g.copy()
        g[near] = False
        for n in range(len(spans)):
            idx = slice(3 * n, 3 * n + 3)
            if g[idx].all() and (unit[idx] >= 0).all():
                shifted[n].append(span_class(False, h['las'][idx], h['union'][idx], r[idx].any(1)))
    records = []
    for n, s in enumerate(spans):
        idx = list(range(3 * n, 3 * n + 3))
        units = [S['current'][unit[i]] if unit[i] >= 0 else None for i in idx]
        unresolved = any(x is None or x['kind'] == 'open' for x in units) or not good[idx].all()
        cls = span_class(unresolved, hits['las'][idx], hits['union'][idx], resp[idx].any(1))
        reason = ('no mapped corridor' if any(x is None for x in units) else
                  'open chain' if any(x['kind'] == 'open' for x in units) else
                  'invalid pixels' if not good[idx].all() else '')
        mid = units[1]
        records.append(dict(
            aoi=area['aid'], way=s['way'], node_a=s['node_a'], node_b=s['node_b'], cls=cls, unresolved_reason=reason,
            corridor=mid['id'] if mid else None, system=f"{area['aid']}:{mid['system']}" if mid else 'none',
            systems_differ=len({x['system'] for x in units if x}) > 1,
            **{f'{p}_{k}': v for j, p in zip(idx, ('end_a', 'mid', 'end_b')) for k, v in dict(
                valid=bool(good[j]), las_hit=bool(hits['las'][j]), union_hit=bool(hits['union'][j]),
                response=bool(resp[j].any()), maps='+'.join(nm for nm, x in zip(names, resp[j]) if x),
                envelope_m=round(float(hi[j] - lo[j]), 1),
                offset_las_m=None if np.isnan(off['las'][j]) else round(float(off['las'][j]), 1),
                offset_union_m=None if np.isnan(off['union'][j]) else round(float(off['union'][j]), 1)).items()},
            shifts_kept=len(shifted[n]), shifted=shift_shares(shifted[n])))
    return records


STAGE_NAMES = {'low': 'mask', 'hysteresis': 'mask', 'centre': 'centreline', 'branch': 'centreline',
               'joined': 'joining', 'length': 'length filter', 'width': 'width filter',
               'simplified': 'simplification', 'nfa': 'NFA filter', 'strict': 'strict NFA filter'}


def b2_stages(area, maps, records):
    """For each B2 span and map, the first stage at which coverage ends at any of its three positions."""
    from subgrid.power_losses import stage_trace
    b2 = [r for r in records if r['cls'] == 'B2']
    if not b2:
        return
    xy = np.vstack([r['_positions'] for r in b2])
    rows, cols, _ = v4.xy_to_rc(xy, area['transform'], area['shape'])
    rc = np.column_stack([rows, cols])
    for name, arr, ridge in (('LAS', maps[0], True), ('P_v4', maps[1], False), ('power U-Net', maps[2], False)):
        trace, _ = stage_trace(area, arr, ridge, rc, np.ones(len(rc), int))
        for n, r in enumerate(b2):
            end = 'covered through every stage'
            for stage, covered in trace.items():
                if not covered[3 * n:3 * n + 3].all():
                    end = STAGE_NAMES.get(stage, stage)
                    break
            r[f'b2_stage_{name}'] = end


def part_a_spans():
    """The 154 long-route spans missing at extraction, with endpoints, from the saved trace and OSM supports."""
    rows = span_outcomes()
    return [dict(aoi=r['aoi'], way=r['way'], node_a=r['node_a'], node_b=r['node_b'], endpoints=r['endpoints'])
            for r in rows if r['group'] == 'long' and r['outcome'] == 'extraction'], rows


def part_a(structures, spans, T, stages=False):
    from subgrid.power_metrics import maps_for
    records = []
    for (cohort, aid), (area, S) in structures.items():
        if cohort != 'v5_test':
            continue
        mine = [s for s in spans if s['aoi'] == aid]
        maps = maps_for(aid, False)
        las_lines = [s['geom'] for s in v5.extract_nms(maps[0], area['valid'], area['transform'], keep_all=True)]
        union = [shape(f['geometry']) for f in load(CACHED / 'comparison' / f'{aid}.geojson')['features']]
        recs = classify_spans(S, area, maps, las_lines, union, mine, T)
        if stages:
            for r, s in zip(recs, mine):
                r['_positions'] = positions(s['endpoints'][None])[0][0]
            b2_stages(area, maps, recs)
            for r in recs:
                r.pop('_positions', None)
        records += recs
        print(now(), 'Part A', aid, f'T={T:g}', Counter(r['cls'] for r in recs), flush=True)
    return records


def summarise_a(records, s3_records):
    classes = [r['cls'] for r in records]
    shares = [r['shifted'] for r in records]
    systems = [r['system'] for r in records]
    by_system = defaultdict(Counter)
    for r in records:
        by_system[r['system']][r['cls']] += 1
    n_shift = [r['shifts_kept'] for r in records]
    expected = {c: len(records) * float(np.mean([s.get(c, 0.0) for s in shares if s])) if any(shares) else None
                for c in CLASS_ORDER[1:]}
    maps = Counter(m for r in records for p in ('end_a', 'mid', 'end_b') for m in r[f'{p}_maps'].split('+') if m)
    without = [r for r in records if r['aoi'] != 'test_v5_03']
    return dict(
        corridor_systems=len(set(systems)), systems=sorted(set(systems)),
        classes={c: classes.count(c) for c in CLASS_ORDER},
        classes_without_test_v5_03={c: sum(r['cls'] == c for r in without) for c in CLASS_ORDER},
        by_system={s: {c: v[c] for c in CLASS_ORDER} for s, v in sorted(by_system.items())},
        expected_by_chance=expected,
        shifts=dict(spans_with_shifts=sum(x > 0 for x in n_shift), spans_without_shifts=sum(x == 0 for x in n_shift),
                    positions_kept=int(sum(n_shift)), positions_possible=len(SHIFTS) * len(n_shift)),
        responses_by_map=dict(maps),
        unresolved_reasons=dict(Counter(r['unresolved_reason'] for r in records if r['cls'] == 'U')),
        b2_stages={m: dict(Counter(r.get(f'b2_stage_{m}') for r in records if r['cls'] == 'B2'))
                   for m in ('LAS', 'P_v4', 'power U-Net')},
        decisions=stability(classes, shares, systems, [r['cls'] for r in s3_records], [r['shifted'] for r in s3_records]),
        decisions_without_test_v5_03=decide([r['cls'] for r in without], [r['shifted'] for r in without],
                                            [r['system'] for r in without]))


def score(a):
    run = a.run
    P = gate(run)
    t0 = time.monotonic()
    out = run / 'score'
    out.mkdir()
    groupings = load(run / 'groupings.json')
    structures = {}
    for cohort in COHORTS:
        for entry in area_entries(cohort):
            area, S = frozen_structure(cohort, entry, groupings)
            structures[(cohort, area['aid'])] = (area, S)
    spans, _ = part_a_spans()
    if len(spans) != EXPECTED['span_trace']['extraction']:
        raise ValueError('the Part A cohort is not the 154 spans')
    a_records = part_a(structures, spans, T_PRIMARY, stages=True)
    a3_records = part_a(structures, spans, T_WIDE)
    summary_a = summarise_a(a_records, a3_records)
    b = part_b(structures, VARIANTS)
    sens = {}
    for limit in SENSITIVITY_M:
        st = {}
        for cohort in COHORTS:
            for entry in area_entries(cohort):
                area, S = frozen_structure(cohort, entry, groupings, group_m=limit)
                st[(cohort, area['aid'])] = (area, S)
        recs = part_a(st, spans, T_PRIMARY)
        sens[f'{limit:g} m'] = dict(part_a={c: sum(r['cls'] == c for r in recs) for c in CLASS_ORDER},
                                    part_b=part_b(st, {'S2': VARIANTS['S2']}, with_chance=False)['pooled']['S2'])
    rows = [{k: (json_value(v)) for k, v in r.items()} for r in a_records]
    write_csv(out / 'part_a_spans.csv', rows)
    write_csv(out / 'part_a_spans_S3.csv', [{k: json_value(v) for k, v in r.items()} for r in a3_records])
    save(out / 'part_a.json', summary_a)
    save(out / 'part_b.json', b)
    save(out / 'sensitivity.json', sens)
    features = []
    for (cohort, aid), (area, S) in structures.items():
        for u in S['current']:
            for p in u['pieces']:
                features.append({'type': 'Feature', 'geometry': mapping(S['pieces'][p]['geom']),
                                 'properties': dict(aoi=aid, unit=u['id'], kind=u['kind'], system=u['system'],
                                                    piece=S['pieces'][p]['id'])})
    save(out / 'corridors_frozen.geojson', {'type': 'FeatureCollection', 'features': features})
    record = dict(created_utc=now(), python=platform.python_version(), revision=commit(), source_sha256=sha(__file__),
                  rules_sha256=sha(RULES), groupings_sha256=sha(run / 'groupings.json'), protocol=P,
                  elapsed_s=round(time.monotonic() - t0, 1))
    save(out / 'run.json', record)
    save(out / 'score.sha256.json', {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    d = summary_a['decisions']
    print('corridor systems', summary_a['corridor_systems'])
    print('classes', summary_a['classes'])
    print('decisions', d['base']['scoring'], '|', d['base']['next'], '| unstable', d['unstable'])


def json_value(v):
    if isinstance(v, dict):
        return ';'.join(f'{k}={x:.3f}' for k, x in sorted(v.items()))
    if isinstance(v, (np.bool_, np.integer, np.floating)):
        return v.item()
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare', help='reference-only corridors, open chains and inspection maps')
    p.add_argument('--out', type=Path, required=True, help='new run folder, runs/power-corridor-rescore-<date>')
    p.set_defaults(func=prepare)
    p = sub.add_parser('check', help='reproduce the saved S0 values and span trace (rules section 8)')
    p.add_argument('--run', type=Path, required=True)
    p.set_defaults(func=check)
    p = sub.add_parser('score', help='Parts A and B, once, after the freeze')
    p.add_argument('--run', type=Path, required=True)
    p.set_defaults(func=score)
    a = parser.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
