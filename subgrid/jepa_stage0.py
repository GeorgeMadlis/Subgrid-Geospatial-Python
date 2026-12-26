"""Diagnose ridge continuity and shortlist losses in an already released comparison.

    python -m subgrid.jepa_stage0 --out runs/<new-directory>

No training or unsealing. Read the released inner and outer maps and the grouped
training baseline. Reconstruct the frozen search and reject any mismatch with
the archived per-area flags. Geometry is in projected metres.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import rasterio
import shapely
from shapely.geometry import LineString, MultiLineString

from subgrid import jepa_compare as jc
from subgrid import linear_v5
from subgrid.corridor_data import commit, load, now, save, sha

RUN = jc.ROOT / 'runs' / 'jepa-compare-20261225'
MAX_BIN_M = 1.0
MAX_ANGLE_DEG = 30.0
STAGES = ('raw_any', 'raw_one', 'extracted_any', 'extracted_one', 'candidate',
          'shortlisted', 'unbridged', 'shortlisted_wide')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def longest_gap(covered, bin_m):
    """Include gaps at either end, including a completely uncovered span."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~np.asarray(covered, bool), False]))
    return float((edges[1::2] - edges[::2]).max(initial=0) * bin_m)


def lateral_offsets(lines, origin, tangent, stations, limit):
    """Nearest signed normal intersection with a locally aligned segment.

    A station with no intersection in the search band is missing. A branch
    ending short of the station cannot stand in for lateral displacement.
    """
    offsets = np.full(len(stations), np.nan)
    frame = np.array([tangent, [-tangent[1], tangent[0]]]).T
    slope_max = math.tan(math.radians(MAX_ANGLE_DEG))
    for line in lines:
        xy = (np.asarray(line.coords) - origin) @ frame
        for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
            dx, dy = x1 - x0, y1 - y0
            if dx == 0 or abs(dy) > slope_max * abs(dx):
                continue
            lo, hi = sorted((x0, x1))
            idx = np.flatnonzero((lo <= stations) & (stations <= hi))
            y = y0 + (stations[idx] - x0) * (dy / dx)
            keep = (np.abs(y) <= limit) & (np.isnan(offsets[idx]) | (np.abs(y) < np.abs(offsets[idx])))
            offsets[idx[keep]] = y[keep]
    return offsets


def median_or_none(values):
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values)]
    return float(np.median(good)) if len(good) else None


def profile(span, branches, p, transform, tol, wide):
    """Axis-length diagnostics on equal bins no wider than MAX_BIN_M.

    Use the pre-link branches returned by extract_nms(use_nfa=False). Count
    each branch at most once per span, including branches touching the ends.
    """
    a, b = np.asarray(span['a']), np.asarray(span['b'])
    axis = LineString([a, b])
    length = axis.length
    require(length > 0, 'Coincident supports')
    n = math.ceil(length / MAX_BIN_M)
    step = length / n
    stations = (np.arange(n) + .5) * step
    unit = (b - a) / length
    xy = a + stations[:, None] * unit
    prob = jc.sample_raster(p, xy, transform)
    distances = shapely.distance(axis, branches)
    close = [line for line, d in zip(branches, distances) if d <= tol]
    covered = np.zeros(n, bool)
    if close:
        covered = shapely.distance(shapely.points(xy), MultiLineString(close)) <= tol
    nearby = [line for line, d in zip(branches, distances) if d <= wide]
    offset = lateral_offsets(nearby, a, unit, stations, wide)
    return {
        'length_m': length, 'axis_p50': median_or_none(prob),
        'finite_fraction': float(np.isfinite(prob).mean()),
        'near_fraction': float(covered.mean()), 'max_gap_m': longest_gap(covered, step),
        'pieces': len(close), 'pieces_per_km': len(close) * 1000 / length,
        'aligned_near': float((np.abs(offset) <= tol).mean()),
        'aligned_wide_only': float((np.abs(offset) > tol).mean()),
        'aligned_missing': float(np.isnan(offset).mean()),
        'offset_abs_p50_m': median_or_none(np.abs(offset)),
        'offset_signed_p50_m': median_or_none(offset),
    }


def support_flags(lines, points, tol):
    """Distinguish pooled proximity from a single continuous covering feature."""
    if not lines or not len(points):
        return np.zeros(len(points), bool), np.zeros(len(points), bool)
    any_piece = (shapely.distance(points, MultiLineString(lines)) <= tol).all(axis=1)
    return any_piece, jc.covered(lines, points, tol)


def check_reconstruction(rows, area, saved):
    for key, name in [('all', 'candidate'), ('primary_stop', 'shortlisted'),
                      ('primary_stop_unbridged', 'unbridged'), ('primary_stop_60m', 'shortlisted_wide')]:
        require([row[name] for row in rows] == saved[key], f'Released flag mismatch: {key}')
    for key in ('paths', 'candidate_km', 'primary_stop_km', 'primary_stop_allowed_km', 'off_power_km'):
        require(math.isclose(area[key], saved[key], abs_tol=1e-8, rel_tol=1e-9),
                f'Released path/budget mismatch: {key}')


def trace(item, p, spans, power, search):
    """Trace the frozen extractor twice, stopping before its internal links in the first pass."""
    valid, transform = item['valid'], item['transform']
    require(p.shape == valid.shape, 'Map shape mismatch')
    tol, wide = search['tolerance_m'], search['sensitivity_tolerance_m']
    raw = [s['geom'] for s in linear_v5.extract_nms(p, valid, transform, use_nfa=False)]
    pieces = [s['geom'] for s in linear_v5.extract_nms(p, valid, transform, eps_log10=0.0)]
    linked = list(jc.lc.paths(pieces, search['gap_factor'] * search['span_m']))
    paths = [line for line, _ in linked]
    order, ranks = jc.rank_paths(item, paths)
    km2 = float(valid.sum()) * abs(transform[0] * transform[4]) / 1e6
    budget = search['budget_km_per_km2'] * km2
    chosen = jc.shortlist(order, ranks, budget * 1000)
    selected = [paths[i] for i in np.flatnonzero(chosen)]
    observed = [MultiLineString([pieces[j] for j in linked[i][1]['fragments']])
                for i in np.flatnonzero(chosen)]
    pts = jc.span_points(spans)
    raw_any, raw_one = support_flags(raw, pts, tol)
    ext_any, ext_one = support_flags(pieces, pts, tol)
    flags = (raw_any, raw_one, ext_any, ext_one, jc.covered(paths, pts, tol),
             jc.covered(selected, pts, tol), jc.covered(observed, pts, tol),
             jc.covered(selected, pts, wide))
    rows = []
    for i, span in enumerate(spans):
        row = dict(zip(STAGES, (int(x[i]) for x in flags)))
        row.update(profile(span, raw, p, transform, tol, wide))
        row['lost_at_shortlist'] = row['candidate'] - row['shortlisted']
        row['gained_at_link'] = int(row['candidate'] and not row['extracted_one'])
        row['lost_at_extraction'] = int(row['raw_any'] and not row['extracted_any'])
        rows.append(row)
    near = power.buffer(tol) if power is not None else None
    area = {
        'raw_branches': len(raw), 'extracted': len(pieces), 'paths': len(paths),
        'candidate_km': sum(line.length for line in paths) / 1000,
        'shortlist_size': len(selected), 'primary_stop_km': sum(line.length for line in selected) / 1000,
        'primary_stop_allowed_km': budget,
        'off_power_km': sum((line.difference(near) if near is not None else line).length
                            for line in selected) / 1000,
    }
    return rows, area

def verify_release(root, inputs):
    """Require both completed score records and release markers before opening any map."""
    fits_dir, stage = root / 'fits', root / 'stage'
    for marker in ('inner_val_scored', 'OUTER_UNSEALED'):
        require((fits_dir / marker).is_file(), f'Partition not released: {marker}')
    protocol = jc.check_stage(stage)
    require('amendments' in protocol, 'Missing budget amendment')
    protocol_hash = inputs(stage / 'protocol.json')
    inputs(stage / 'amendment_1.json')
    fit_hash = inputs(fits_dir / 'fits.json', protocol['amendments'][0]['fits_sha256'])
    fits = load(fits_dir / 'fits.json')
    require(fits['protocol_sha256'] == protocol_hash, 'Fits from another protocol')
    scores = {}
    for part, key in [('inner_val', 'inner'), ('outer', 'outer')]:
        path = root / f'score_{key}' / f'score_{part}.json'
        inputs(path)
        score = load(path)
        require(score['partition'] == part and score['protocol_sha256'] == protocol_hash
                and score['fits_sha256'] == fit_hash, f'Wrong release record: {part}')
        scores[part] = score
    return protocol, fits, scores


def area_inputs(a, meta, refit, inputs):
    """Read only the validity mask, road raster and mapped power geometry."""
    aid = a['aoi_id']
    t = np.array(a['transform'])
    require(a['crs'] == 'EPSG:3301' and t[1] == t[3] == 0, f'Unexpected grid: {aid}')
    cache = jc.v4.CACHE / f'{aid}.npz'
    inputs(cache, refit['cache_sha256'][aid])
    with np.load(cache) as data:
        valid = data['valid']
        require(np.allclose(data['transform'], t, rtol=0, atol=1e-6), f'Cache transform: {aid}')
    moss = jc.las.MOSS / aid
    inputs(moss / 'inference.json')
    path = moss / 'moss_p10_max.tif'
    inputs(path, load(moss / 'inference.json')['outputs'][path.name])
    with rasterio.open(path) as src:
        require(src.crs.to_epsg() == 3301 and src.shape == valid.shape == tuple(a['shape'])
                and np.allclose(tuple(src.transform)[:6], t, rtol=0, atol=1e-6), f'Road grid: {aid}')
        road = src.read(1)
    osm = 'osm/overpass_power.json'
    inputs(Path(a['dir']) / osm, meta['inputs_sha256'][osm])
    power, _ = jc.osm_lines(a)
    return {'valid': valid & np.isfinite(road), 'transform': t, 'maps': {'MOSS_max': road}}, power


def map_files(part, protocol, fits):
    suffix = {'train': 'train_oof', 'inner_val': 'inner_val', 'outer': 'outer_SEALED'}[part]
    name = f'P_v4_{suffix}.npz'
    yield 'A0', jc.REFIT / name, protocol['pv4']['refit_files_sha256'][name]
    if part != 'train':
        for arm in ('A1', 'C2', 'D2'):
            for seed in (protocol['seeds'] if protocol['arms'][arm]['seeded'] else [None]):
                label = arm if seed is None else f'{arm}_s{seed}'
                name = f'{label}_{suffix}.npz'
                yield label, RUN / 'fits' / name, fits['files_sha256'][name]


def summarise(rows, areas, baseline):
    """One map at a time, paired with the same partition's unseeded baseline."""
    require(len(rows) == len(baseline) > 0, 'Unmatched baseline')
    require(all(r['pair'] == b['pair'] for r, b in zip(rows, baseline)), 'Span order changed')
    totals = {k: sum(r[k] for r in rows) for k in (*STAGES, 'lost_at_shortlist', 'gained_at_link',
                                                 'lost_at_extraction')}
    for k in ('candidate', 'shortlisted'):
        totals[k + '_gains'] = sum(r[k] > b[k] for r, b in zip(rows, baseline))
        totals[k + '_losses'] = sum(r[k] < b[k] for r, b in zip(rows, baseline))
    length = sum(r['length_m'] for r in rows)
    return {
        'n': len(rows), **totals,
        'mean_axis_p50': mean(r['axis_p50'] for r in rows if r['axis_p50'] is not None),
        'mean_max_gap_m': mean(r['max_gap_m'] for r in rows),
        'pieces_per_km': sum(r['pieces'] for r in rows) * 1000 / length,
        **{k: sum(r['length_m'] * r[k] for r in rows) / length
           for k in ('near_fraction', 'aligned_near', 'aligned_wide_only', 'aligned_missing')},
        **{k: sum(a[k] for a in areas) for k in
           ('primary_stop_km', 'primary_stop_allowed_km', 'off_power_km', 'candidate_km')},
    }


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    require(not out.exists(), f'Choose a new output directory: {out}')
    digests = {}

    def inputs(path, expected=None):
        digest = sha(path)
        require(expected is None or digest == expected, f'Input changed: {path.name}')
        digests[str(path.relative_to(jc.ROOT))] = digest
        return digest

    protocol, fits, scores = verify_release(RUN, inputs)
    split = jc.WP0 / 'split_manifest.json'
    inputs(split, protocol['wp0']['manifest_sha256'])
    wp = load(split)
    registry = jc.las.OUT / 'aois.json'
    inputs(registry, wp['registry_sha256'])
    aois = {a['aoi_id']: a for a in load(registry)['aois'] if a['split'] == 'dev'}
    inputs(jc.REFIT / 'refit.json')
    refit = load(jc.REFIT / 'refit.json')
    require(refit['wp0_manifest_sha256'] == protocol['wp0']['manifest_sha256']
            and refit['files_sha256'] == protocol['pv4']['refit_files_sha256'], 'Wrong refit')
    components = {a: c['component'] for c in wp['components'] for a in c['areas']}
    context = {a: area_inputs(aois[a], meta, refit, inputs) for a, meta in wp['areas'].items()}
    summaries, span_rows, area_rows, seen = {}, [], [], set()
    for part in ('train', 'inner_val', 'outer'):
        ids = wp['partitions'][part]['areas']
        score = scores.get(part)
        summaries[part] = {}
        systems = protocol['systems'][part] if score else {}
        baseline = None
        for label, path, digest in map_files(part, protocol, fits):
            traced, costs = [], []
            inputs(path, digest)
            if score:
                require(set(score['per_map'][label]) == set(ids), 'Incomplete release record')
            with np.load(path) as data:
                require(set(data.files) == set(ids), f'Wrong areas: {label}')
                for aid in ids:
                    spans = wp['areas'][aid]['spans']
                    item, power = context[aid]
                    rows, area = trace(item, data[aid], spans, power, protocol['search'])
                    if score:
                        check_reconstruction(rows, area, score['per_map'][label][aid])
                    tags = {'partition': part, 'map': label, 'area': aid, 'component': components[aid]}
                    costs.append({**tags, **area})
                    for span, row in zip(spans, rows, strict=True):
                        pair = '-'.join(map(str, sorted(span['nodes'])))
                        if baseline is None:
                            require(pair not in seen, f'Duplicate support pair: {pair}')
                            seen.add(pair)
                        traced.append({**tags, 'system': systems[str(span['way'])] if score else '',
                                       'way': span['way'], 'pair': pair, 'stratum': span['stratum'], **row})
            if baseline is None:
                baseline = traced
            summary = summarise(traced, costs, baseline)
            if score:
                require(len(traced) == len(score['spans'])
                        and summary['shortlisted'] == score['table'][label]['primary_stop']
                        and summary['candidate'] == score['table'][label]['all'], 'Released total mismatch')
            summaries[part][label] = summary
            print(part, label, len(traced), 'spans, candidates/shortlisted:',
                  summary['candidate'], summary['shortlisted'], flush=True)
            span_rows.extend(traced)
            area_rows.extend(costs)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'spans.csv', span_rows)
    write_csv(out / 'areas.csv', area_rows)
    save(out / 'summary.json', summaries)
    save(out / 'manifest.json', {
        'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
        'python': sys.version, 'numpy': np.__version__, 'shapely': shapely.__version__,
        'rasterio': rasterio.__version__, 'max_bin_m': MAX_BIN_M, 'max_angle_deg': MAX_ANGLE_DEG,
        'search': protocol['search'], 'inputs_sha256': digests,
        'outputs_sha256': {f: sha(out / f) for f in ('spans.csv', 'areas.csv', 'summary.json')},
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
