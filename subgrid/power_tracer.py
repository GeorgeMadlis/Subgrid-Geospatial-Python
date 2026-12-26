"""WP2a: trace power routes on the saved v5 maps by minimising an energy, replanning after each step.

See tasks/Power-Tracer.md and the research plan 03_Disciplines/JEPA_Power_Line_Detection_Plan.md.

Commands (run from the repository root, each into a new --out directory)
  landscape  G2 check on development routes for every candidate map
  select     choose the map and stop threshold on development only, then freeze protocol.json
  score      run the frozen protocol once on development and the four v5 areas

No mapped coordinates, classes or support positions enter seeding, tracing or ranking. Mapped
high-voltage spans enter only the landscape check, the development selection and the scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry import LineString, mapping

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.corridor_review import hits
from subgrid.linear_v4 import sample_raster
from subgrid.linear_v5 import extract_nms
from subgrid.power_spans import runs

ROOT = Path(__file__).resolve().parent.parent
V5 = ROOT / 'runs' / 'linear-v5'
V4 = ROOT / 'runs' / 'linear-v4'
MAPS = ('LAS', 'POW', 'PV4', 'MAX')

# Fixed before any development result was seen. See the task note for reasons.
FIXED = dict(step_m=40.0, horizon=8, samples=256, elites=16, iterations=3, sigma0_deg=8.0,
             max_turn_deg=15.0, turn_cost=0.5, smooth_px=1.0, p_floor=0.02, p_seed=0.6,
             seed_window_px=15, max_gap_m=120.0, min_length_m=200.0, loop_m=15.0,
             max_length_m=30000.0, dedupe_m=20.0, dedupe_frac=0.7, seed_clear_m=40.0)
P_STOP = (0.2, 0.3, 0.4)
LANDSCAPE = dict(ray_m=320.0, offsets_deg=np.arange(-30, 30.1, 2.5), tolerance_deg=5.0,
                 point_spacing_m=100.0, end_trim_m=100.0, pass_fraction=0.6)


def plain(v):
    """Convert NumPy values and containers for JSON."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    return v


# ---------- inputs ----------

def maps_for(a):
    """Area item from the MOSS-LAS loader plus the saved power maps."""
    it = las.load_item(a)
    aid = a['aoi_id']
    if a['split'] == 'dev':
        pow_ = np.mean([np.load(V5 / 'oof' / f'UNET_P_s{s}_P.npz')[aid] for s in range(3)], 0)
        pv4 = np.load(V4 / 'oof' / 'P_v4.npz')[aid]
    elif a['split'] == 'test_v5':
        pow_ = np.load(V5 / 'test_pred' / 'v5_maps_used.npz')[f'POW__{aid}']
        pv4 = np.load(V5 / 'test_pred' / 'HGB_P_v4.npz')[aid]
    else:
        raise ValueError(f'No v5 maps for {aid}')
    it['maps'].update(LAS=it['maps']['V5_LAS'], POW=pow_.astype('float32'), PV4=pv4.astype('float32'),
                      MAX=np.fmax(it['maps']['V5_LAS'], pow_).astype('float32'))
    return it


class Field:
    """Smoothed probability with bilinear lookup in EPSG:3301 metres. Invalid cells are NaN."""

    def __init__(self, p, valid, t, smooth_px, p_floor):
        p = np.where(valid, np.nan_to_num(p), 0.0).astype('float32')
        weight = ndimage.gaussian_filter(valid.astype('float32'), smooth_px)
        smooth = ndimage.gaussian_filter(p, smooth_px)
        with np.errstate(invalid='ignore', divide='ignore'):
            self.p = np.where(weight > 0.5, smooth / weight, np.nan).astype('float32')
        self.t, self.floor = t, p_floor
        self.shape = p.shape
        x0, y0 = t[2], t[5] + t[4] * p.shape[0]
        self.bounds = (x0, y0, t[2] + t[0] * p.shape[1], t[5])

    def sample(self, xy):
        xy = np.asarray(xy, float)
        cols = (xy[..., 0] - self.t[2]) / self.t[0] - 0.5
        rows = (xy[..., 1] - self.t[5]) / self.t[4] - 0.5
        inside = (rows >= 0) & (rows <= self.shape[0] - 1) & (cols >= 0) & (cols <= self.shape[1] - 1)
        out = ndimage.map_coordinates(np.nan_to_num(self.p, nan=-1.0), [rows.ravel(), cols.ravel()],
                                      order=1, mode='nearest').reshape(rows.shape)
        nanmask = ndimage.map_coordinates(np.isnan(self.p).astype('float32'), [rows.ravel(), cols.ravel()],
                                          order=1, mode='nearest').reshape(rows.shape) > 0
        out = np.where(inside & ~nanmask, out, np.nan)
        return out, inside

    def cost(self, xy, p_stop):
        """Class cost -log p. Cloud or missing cells cost the same as the stop level: neutral."""
        p, inside = self.sample(xy)
        p = np.where(np.isnan(p), np.where(inside, p_stop, self.floor), p)
        return -np.log(np.clip(p, self.floor, 1.0)), inside


# ---------- the tracer ----------

def rollout(xy0, theta0, turns, step_m, n_sub=4):
    """Positions along each planned sequence. turns has shape (N, H) in radians."""
    heading = theta0 + np.cumsum(turns, axis=1)
    frac = np.arange(1, n_sub + 1) / n_sub
    d = np.stack([np.cos(heading), np.sin(heading)], -1) * step_m
    ends = xy0 + np.cumsum(d, axis=1)
    starts = np.concatenate([np.broadcast_to(xy0, (len(turns), 1, 2)), ends[:, :-1]], 1)
    sub = starts[:, :, None, :] + d[:, :, None, :] * frac[None, None, :, None]
    return heading, ends, sub


def plan(field, xy, theta, mu, rng, cfg, p_stop):
    """Cross-entropy method over turn sequences. Returns the best sequence and its step costs."""
    H, N = cfg['horizon'], cfg['samples']
    lim = math.radians(cfg['max_turn_deg'])
    sigma = np.full(H, math.radians(cfg['sigma0_deg']))
    best, best_e, best_steps, best_inside = None, np.inf, None, None
    for _ in range(cfg['iterations']):
        turns = np.clip(mu + sigma * rng.standard_normal((N, H)), -lim, lim)
        turns[0] = np.clip(mu, -lim, lim)  # keep the warm start as a candidate
        _, _, sub = rollout(xy, theta, turns, cfg['step_m'])
        cost, inside = field.cost(sub, p_stop)
        steps = cost.mean(-1)
        energy = steps.sum(1) + cfg['turn_cost'] * np.abs(turns).sum(1)
        energy = np.where(inside.all((1, 2)), energy, energy + 1e3 * (~inside).sum((1, 2)))
        order = np.argsort(energy, kind='stable')
        if energy[order[0]] < best_e:
            best_e, best = energy[order[0]], turns[order[0]].copy()
            best_steps, best_inside = steps[order[0]], inside[order[0]].all(-1)
        elite = turns[order[:cfg['elites']]]
        mu, sigma = elite.mean(0), np.maximum(elite.std(0), math.radians(1.0))
    return best, best_steps, best_inside


def trace_one(field, xy, theta, cfg, p_stop, rng, others):
    """Walk from a seed in one direction. Replan after every step and stop on weak evidence."""
    pts, weak, mu = [np.asarray(xy, float)], [], np.zeros(cfg['horizon'])
    c_stop = -math.log(p_stop)
    reason, gap = 'length', 0.0
    while len(pts) * cfg['step_m'] < cfg['max_length_m']:
        turns, steps, inside = plan(field, pts[-1], theta, mu, rng, cfg, p_stop)
        if not inside[0]:
            reason = 'boundary'
            break
        is_weak = steps[0] > c_stop
        # Model predictive control: a weak next step is taken only if the plan finds evidence again
        # within the horizon and the bridged length stays within the gap budget.
        if is_weak and not (steps[1:] <= c_stop).any():
            reason = 'no evidence ahead'
            break
        theta = theta + turns[0]
        nxt = pts[-1] + cfg['step_m'] * np.array([math.cos(theta), math.sin(theta)])
        if len(pts) > 5 and np.min(np.linalg.norm(np.asarray(pts[:-5]) - nxt, axis=1)) < cfg['loop_m']:
            reason = 'loop'
            break
        pts.append(nxt)
        weak.append(is_weak)
        gap = gap + cfg['step_m'] if is_weak else 0.0
        if gap > cfg['max_gap_m']:
            reason = 'gap'
            break
        if others is not None and shapely.distance(others, shapely.Point(nxt)) < cfg['loop_m']:
            reason = 'joined'
            break
        mu = np.r_[turns[1:], 0.0]
    while weak and weak[-1]:  # never end a path on a bridged step
        weak.pop()
        pts.pop()
    return np.asarray(pts), np.asarray(weak, bool), reason


def seed_bearing(field, xy, p_stop, ray_m=160.0, step_deg=5.0):
    """Bearing of the lowest mean class cost along a straight line through the seed, both ways."""
    angles = np.radians(np.arange(0, 180, step_deg))
    s = np.arange(-ray_m, ray_m + 1, 10.0)
    pts = xy + s[None, :, None] * np.stack([np.cos(angles), np.sin(angles)], -1)[:, None, :]
    cost, inside = field.cost(pts, p_stop)
    energy = np.where(inside, cost, np.nan)
    return float(angles[int(np.nanargmin(np.nanmean(energy, 1)))])


def seeds(field, valid, cfg, raw=None, p_stop=0.3):
    """Blind seeds: local maxima of the smoothed map whose raw value is at least p_seed."""
    p = np.nan_to_num(field.p)
    raw = p if raw is None else np.nan_to_num(raw)
    peak = (raw >= cfg['p_seed']) & (p == ndimage.maximum_filter(p, cfg['seed_window_px'])) & valid
    rows, cols = np.nonzero(peak)
    order = np.argsort(-p[rows, cols], kind='stable')
    t = field.t
    for r, cc in zip(rows[order], cols[order]):
        xy = np.array([t[2] + (cc + 0.5) * t[0], t[5] + (r + 0.5) * t[4]])
        yield xy, seed_bearing(field, xy, p_stop), float(p[r, cc])


def trace_area(field, valid, cfg, p_stop, seed, raw=None):
    rng = np.random.default_rng(seed)
    paths, meta = [], []
    accepted = None
    for xy, theta, strength in seeds(field, valid, cfg, raw, p_stop):
        if accepted is not None and shapely.distance(accepted, shapely.Point(xy)) < cfg['seed_clear_m']:
            continue
        fwd, wf, rf = trace_one(field, xy, theta, cfg, p_stop, rng, accepted)
        bwd, wb, rb = trace_one(field, xy, theta + math.pi, cfg, p_stop, rng, accepted)
        coords = np.vstack([bwd[::-1], fwd[1:]])
        weak = np.r_[wb[::-1], wf]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if line.length < cfg['min_length_m']:
            continue
        if accepted is not None:
            near = shapely.distance(accepted, shapely.line_interpolate_point(
                line, np.arange(5, line.length, 10))) < cfg['dedupe_m']
            if near.mean() > cfg['dedupe_frac']:
                continue
        paths.append(line)
        meta.append({'seed_p': strength, 'bridged_m': float(weak.sum() * cfg['step_m']),
                     'gaps_m': [float(cfg['step_m'])] * int(weak.sum()), 'ends': [rb, rf],
                     'length_m': line.length})
        accepted = shapely.union_all(paths)
    return paths, meta


# ---------- ranking, budget and scores ----------

def rank(it, lines, metas):
    rows = []
    for ln, meta in zip(lines, metas):
        xy, _ = las.profile_points(ln)
        prob = sample_raster(it['maps']['MOSS_max'], xy, it['transform'])
        median = float(np.nanmedian(prob)) if np.isfinite(prob).any() else 1.0
        rows.append(dict(meta, length=ln.length, road_median=median, moss=ln.length * (1 - median),
                         reference=las.seg_truth({'geom': ln}, it)))
    order = sorted(range(len(rows)), key=lambda k: -rows[k]['moss'])
    return order, rows


def shortlist(order, rows, budget_m, skip=False):
    """Primary rule: stop before the first path that would exceed the budget. Sensitivity: skip it."""
    used, chosen = 0.0, np.zeros(len(rows), bool)
    for i in order:
        if used + rows[i]['length'] > budget_m:
            if skip:
                continue
            break
        used += rows[i]['length']
        chosen[i] = True
    return chosen


def valid_km2(it):
    return float(it['valid'].sum()) * abs(it['transform'][0] * it['transform'][4]) / 1e6


def span_masks(lines, coords):
    n = len(coords) - 1
    if not lines:
        return np.zeros((0, n), bool)
    return np.asarray([hits(ln, coords) for ln in lines], bool).reshape(-1, n)


def candidates(it, arm, cfg, protocol, seed):
    """Candidate paths for one arm on one area, with path metadata."""
    t = it['transform']
    if arm == 'B0_v5_las_ridge':
        objs = load(las.OUT / 'objects' / f"{it['aid']}_objects_epsg3301.geojson")['features']
        pieces = [shapely.geometry.shape(f['geometry']) for f in objs if f['properties']['map'] == 'V5_LAS']
        linked = list(lc.paths(pieces, 3 * protocol['span_m']))
        return [ln for ln, _ in linked], [m for _, m in linked]
    p = it['maps'][protocol['map']]
    if arm == 'B1_ridge_same_map':
        segs = extract_nms(p, it['valid'], t, eps_log10=0.0)
        pieces = [s['geom'] for s in segs]
        linked = list(lc.paths(pieces, 3 * protocol['span_m']))
        return [ln for ln, _ in linked], [m for _, m in linked]
    if arm == 'T_tracer':
        field = Field(p, it['valid'], t, cfg['smooth_px'], cfg['p_floor'])
        return trace_area(field, it['valid'], cfg, protocol['p_stop'], seed, raw=p)
    raise ValueError(arm)


def evaluate(areas, arms, cfg, protocol, groups):
    """Span coverage for every arm, all candidates and within the km budget."""
    totals, per_path = {}, []
    by_area = {}
    for a, spans, coords in groups:
        by_area.setdefault(a['aoi_id'], (a, []))[1].append((spans, coords))
    for aid, (a, routes) in by_area.items():
        it = maps_for(a)
        budget = protocol['budget_km_per_km2'] * valid_km2(it) * 1000
        seed = int.from_bytes(aid.encode(), 'little') % 2**31
        for arm in arms:
            lines, metas = candidates(it, arm, cfg, protocol, seed)
            order, rows = rank(it, lines, metas)
            chosen = shortlist(order, rows, budget)
            skipped = shortlist(order, rows, budget, skip=True)
            for i, r in enumerate(rows):
                per_path.append({'aoi': aid, 'split': a['split'], 'arm': arm, 'chosen': bool(chosen[i]),
                                 **{k: r[k] for k in ('length', 'road_median', 'moss', 'reference')},
                                 'bridged_m': float(sum(g for g in r.get('gaps_m', []) if g > lc.JUNCTION_M))})
            for spans, coords in routes:
                group = ('mv_' if spans[0]['vcls'] == 'mv' else 'hv_') + (
                    'long' if len(spans) >= lc.N_SPANS else 'short')
                full = span_masks(lines, coords)
                key = f"{a['split']}|{group}|{arm}"
                c = totals.setdefault(key, Counter())
                c.update(spans=len(spans), any_path=int(full.any(0).sum()),
                         shortlist=int(full[chosen].any(0).sum()) if len(full) else 0,
                         shortlist_skip=int(full[skipped].any(0).sum()) if len(full) else 0)
                c.update({f'area_{aid}_spans': len(spans),
                          f'area_{aid}_shortlist': int(full[chosen].any(0).sum()) if len(full) else 0})
            key = f"{a['split']}|budget|{arm}"
            totals.setdefault(key, Counter()).update(
                budget_km=budget / 1000, shortlist_km=sum(r['length'] for r, ch in zip(rows, chosen) if ch) / 1000,
                paths=len(rows), shortlisted=int(chosen.sum()),
                skip_km=sum(r['length'] for r, ch in zip(rows, skipped) if ch) / 1000)
        del it
    return {k: dict(v) for k, v in totals.items()}, per_path


def composition(per_path):
    out = {}
    for r in per_path:
        if not r['chosen']:
            continue
        key = f"{r['split']}|{r['arm']}"
        c = out.setdefault(key, Counter())
        c[r['reference'] + '_km'] += r['length'] / 1000
        c['bridged_km'] += r['bridged_m'] / 1000
    return {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in out.items()}


# ---------- G2 landscape ----------

def route_points(spans, coords, cfg):
    line = LineString(coords)
    s = np.arange(cfg['end_trim_m'], line.length - cfg['end_trim_m'], cfg['point_spacing_m'])
    for d in s:
        p, q = line.interpolate(d - 5), line.interpolate(d + 5)
        yield np.array(line.interpolate(d).coords[0]), math.atan2(q.y - p.y, q.x - p.x)


def landscape(out):
    areas = load(las.OUT / 'aois.json')['aois']
    groups = [g for g in runs(areas) if g[0]['split'] == 'dev' and g[1][0]['vcls'] == 'hv']
    result = {}
    offsets = np.radians(LANDSCAPE['offsets_deg'])
    ray = np.arange(10, LANDSCAPE['ray_m'] + 1, 10)
    cache = {}
    for name in MAPS:
        within, total, curves = 0, 0, []
        split = Counter()  # descriptive only: is the map responding (>= 0.4) at the route point?
        for a, spans, coords in groups:
            aid = a['aoi_id']
            if aid not in cache:
                cache[aid] = maps_for(a)
            it = cache[aid]
            field = Field(it['maps'][name], it['valid'], it['transform'], FIXED['smooth_px'], FIXED['p_floor'])
            for xy, theta in route_points(spans, coords, LANDSCAPE):
                e = []
                for sign in (0.0, math.pi):
                    ang = theta + sign + offsets
                    pts = xy + ray[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[:, None, :]
                    cost, inside = field.cost(pts, 0.3)
                    e.append(np.where(inside, cost, np.nan))
                energy = np.nanmean(np.concatenate(e, 1), 1)
                if not np.isfinite(energy).all():
                    continue
                total += 1
                best = LANDSCAPE['offsets_deg'][int(np.argmin(energy))]
                ok = abs(best) <= LANDSCAPE['tolerance_deg']
                within += ok
                here = field.sample(xy[None])[0][0]
                tag = 'responding' if np.isfinite(here) and here >= 0.4 else 'not_responding'
                split.update({tag: 1, tag + '_within': int(ok)})
                curves.append(energy - energy.min())
        mean_curve = np.mean(curves, 0) if curves else []
        result[name] = {'points': total, 'within_tolerance': within,
                        'fraction': within / total if total else None,
                        'passes': bool(total and within / total >= LANDSCAPE['pass_fraction']),
                        'by_response': dict(split),
                        'mean_relative_energy': [round(float(v), 4) for v in mean_curve]}
        print(name, result[name]['points'], result[name]['fraction'], flush=True)
    save(out / 'landscape.json', plain({'created_utc': now(), 'source_commit': commit(),
                                              'source_sha256': sha(__file__), 'rules': LANDSCAPE, 'maps': result}))
    return result


# ---------- selection and scoring ----------

def dev_budget(areas):
    """Freeze km per valid km2 from the saved development MOSS shortlist (top tenth by MOSS)."""
    review = load(ROOT / 'runs' / 'tower-placement' / 'review.json')['metrics']['dev']['moss']
    km2 = sum(valid_km2(maps_for(a)) for a in areas if a['split'] == 'dev')
    return review['review_km'] / km2, review['review_km'], km2


def select(out, landscape_path):
    areas = load(las.OUT / 'aois.json')['aois']
    land = load(landscape_path)['maps']
    span_m = load(lc.OUT / 'results.json')['span_m']
    rate, km, km2 = dev_budget(areas)
    groups = [g for g in runs(areas) if g[0]['split'] == 'dev']
    trials = []
    for name in MAPS:
        if not land[name]['passes']:
            print('skip', name, 'landscape failed', flush=True)
            continue
        for p_stop in P_STOP:
            protocol = {'map': name, 'p_stop': p_stop, 'span_m': span_m, 'budget_km_per_km2': rate}
            totals, per_path = evaluate(areas, ['T_tracer'], FIXED, protocol, groups)
            hv = sum(totals.get(f'dev|hv_{g}|T_tracer', {}).get('shortlist', 0) for g in ('long', 'short'))
            comp = composition(per_path).get('dev|T_tracer', {})
            power_km = comp.get('power_hv_km', 0) + comp.get('power_mv_km', 0)
            listed = sum(v for k, v in comp.items() if k.endswith('_km') and k != 'bridged_km')
            trials.append({'map': name, 'p_stop': p_stop, 'hv_spans_shortlist': hv,
                           'power_fraction_km': power_km / listed if listed else 0.0, 'totals': totals})
            print(name, p_stop, hv, round(trials[-1]['power_fraction_km'], 3), flush=True)
    if not trials:
        raise SystemExit('G2 failed for every map: no tracer protocol is frozen')
    best = max(trials, key=lambda r: (r['hv_spans_shortlist'], r['power_fraction_km'], -P_STOP.index(r['p_stop'])))
    protocol = {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
                'landscape_sha256': sha(landscape_path), 'registry_sha256': sha(las.OUT / 'aois.json'),
                'map': best['map'], 'p_stop': best['p_stop'], 'span_m': span_m,
                'budget_km_per_km2': rate, 'budget_source': {'dev_moss_review_km': km, 'dev_valid_km2': km2},
                'fixed': FIXED, 'selection_rule': 'most development hv spans in the shortlist, then power share '
                'of shortlisted km, then the lower stop threshold', 'trials': trials}
    save(out / 'protocol.json', plain(protocol))
    print('frozen', best['map'], best['p_stop'])


def score(out, protocol_path):
    protocol = load(protocol_path)
    if protocol['source_sha256'] != sha(__file__):
        raise SystemExit('The tracer source changed after the protocol was frozen')
    areas = load(las.OUT / 'aois.json')['aois']
    if sha(las.OUT / 'aois.json') != protocol['registry_sha256']:
        raise SystemExit('Area registry changed')
    groups = [g for g in runs(areas) if g[0]['split'] in ('dev', 'test_v5')]
    arms = ['B0_v5_las_ridge', 'B1_ridge_same_map', 'T_tracer']
    start = time.monotonic()
    totals, per_path = evaluate(areas, arms, protocol['fixed'], protocol, groups)
    save(out / 'results.json', plain({'created_utc': now(), 'source_commit': commit(),
                                             'source_sha256': sha(__file__), 'protocol_sha256': sha(protocol_path),
                                             'totals': totals, 'composition': composition(per_path),
                                             'runtime_s': time.monotonic() - start}))
    with (out / 'paths.json').open('x') as f:
        json.dump(plain(per_path), f)
    for k in sorted(totals):
        if '|budget|' in k or 'hv_long' in k or 'hv_short' in k:
            print(k, {kk: v for kk, v in totals[k].items() if not kk.startswith('area_')})


def export(out, protocol_path, aid):
    """Write the candidate paths of every arm for one area as EPSG:3301 GeoJSON for inspection."""
    protocol = load(protocol_path)
    a = next(x for x in load(las.OUT / 'aois.json')['aois'] if x['aoi_id'] == aid)
    it = maps_for(a)
    budget = protocol['budget_km_per_km2'] * valid_km2(it) * 1000
    seed = int.from_bytes(aid.encode(), 'little') % 2**31
    features = []
    for arm in ('B0_v5_las_ridge', 'B1_ridge_same_map', 'T_tracer'):
        lines, metas = candidates(it, arm, protocol['fixed'], protocol, seed)
        order, rows = rank(it, lines, metas)
        chosen = shortlist(order, rows, budget)
        for ln, r, ch in zip(lines, rows, chosen):
            features.append({'type': 'Feature', 'geometry': mapping(ln),
                             'properties': {'arm': arm, 'chosen': bool(ch), 'length': r['length'],
                                            'moss': r['moss'], 'reference': r['reference']}})
    save(out / f'{aid}_paths_epsg3301.geojson', plain({'type': 'FeatureCollection', 'features': features}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('landscape').add_argument('--out', type=Path, required=True)
    s = sub.add_parser('select')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--landscape', type=Path, required=True)
    s = sub.add_parser('score')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--protocol', type=Path, required=True)
    s = sub.add_parser('export')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--protocol', type=Path, required=True)
    s.add_argument('--aoi', required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=args.cmd == 'export')
    if args.cmd == 'landscape':
        landscape(args.out)
    elif args.cmd == 'select':
        select(args.out, args.landscape)
    elif args.cmd == 'score':
        score(args.out, args.protocol)
    else:
        export(args.out, args.protocol, args.aoi)


if __name__ == '__main__':
    main()
