"""Trace v5 power losses on the four reused AOIs. No fitting or threshold changes."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import rasterio.features
import shapely
from affine import Affine
from scipy import ndimage
from shapely.geometry import LineString, shape, mapping
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize

from subgrid import linear_v4 as v4, linear_v5 as v5
from subgrid.corridor_data import load, save, sha
from subgrid.power_metrics import maps_for, hits

RES = v4.RES
FIELDS = ('low', 'hysteresis', 'centre', 'branch', 'joined', 'length', 'width',
          'simplified', 'nfa', 'deduplicated')


def angle(v):
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180


def bend(a, b):
    return np.abs((a-b+90) % 180 - 90)


def direction(lines, s):
    v = (shapely.get_coordinates(shapely.line_interpolate_point(lines, np.minimum(s+5, shapely.length(lines))))
         - shapely.get_coordinates(shapely.line_interpolate_point(lines, np.maximum(s-5, 0))))
    return angle(v)


def reference(it):
    """Match v4 sampling order exactly, retaining subpixel positions and local bearings."""
    box = shapely.box(*it['bounds'])
    pieces, roads = {1: [], 2: []}, []
    for feat in it['ref']:
        cls = feat['properties']['cls']
        if cls not in (1, 2, 3, 4):
            continue
        geom = shape(feat['geometry']).intersection(box)
        for line in shapely.get_parts(geom):
            if not isinstance(line, LineString) or line.is_empty:
                continue
            if cls in (3, 4):
                xy = np.asarray(line.coords)[:, :2]
                edges = np.stack((xy[:-1], xy[1:]), axis=1)
                roads.extend(edges[np.any(edges[:, 0] != edges[:, 1], axis=1)])
                continue
            if line.length < RES:
                continue
            s = np.arange(RES/2, line.length, RES)
            xy = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
            r, c, ok = v4.xy_to_rc(xy, it['transform'], it['shape'])
            ok[ok] = it['valid'][r[ok], c[ok]]
            pieces[cls].append(np.column_stack((r, c, xy, direction(line, s)))[ok])
    refs = v4.ref_samples(it)
    for cls in (1, 2):
        pieces[cls] = np.vstack(pieces[cls]) if pieces[cls] else np.empty((0, 5))
        if not np.array_equal(refs[cls], pieces[cls][:, :2]):
            raise ValueError('Different sample order or validity mask')
    arr = np.vstack(list(pieces.values()))
    voltage = np.repeat([1, 2], [len(refs[1]), len(refs[2])])
    return refs, arr[:, :2].astype(int), arr[:, 2:4], arr[:, 4], voltage, np.asarray(roads)


def road_context(points, headings, roads):
    """Distance to a locally parallel road and flag proximity to a transverse road."""
    parallel = np.full(len(headings), np.inf)
    cross = np.zeros(len(headings), bool)
    if len(roads):
        lines = shapely.linestrings(roads)
        p, j = shapely.STRtree(lines).query(points, predicate='dwithin', distance=100)
        dev = bend(headings[p], angle(roads[:, 1] - roads[:, 0])[j])
        dist = shapely.distance(points[p], lines[j])
        np.minimum.at(parallel, p[dev <= 20], dist[dev <= 20])
        cross[p[(dev >= 60) & (dist <= 25)]] = True
    return parallel, cross


def pixel_hits(it, mask, rc, voltage):
    if not mask.any():
        return np.zeros(len(rc), bool)
    d = ndimage.distance_transform_edt(~mask)[tuple(rc.T)] * RES
    return d <= np.where(voltage == 1, v4.TOL[1], v4.TOL[2])


def stage_trace(it, p, ridge, rc, voltage):
    """Inspect actual intermediates. Reconcile all retained geometries with the original extractor."""
    valid, transform = it['valid'], it['transform']
    region = apply_hysteresis_threshold(np.nan_to_num(p), .4, .6) & valid
    centre = v5.ridge_nms_mask(p, valid) & region if ridge else region
    trace = {}

    def record(name, grid):
        trace[name] = pixel_hits(it, grid, rc, voltage)

    def lines(name, geoms):
        record(name, v4.rasterise_lines(geoms, it))

    record('low', (p > .4) & valid)
    record('hysteresis', region)
    record('centre', skeletonize(centre))
    branches = [s['geom'] for s in v4.extract_lines(p, valid, transform, use_nfa=False, mask=centre)]
    lines('branch', branches)
    links = v4.link_gaps(branches)
    joined = list(shapely.get_parts(shapely.line_merge(shapely.union_all(branches+links)))) if links else branches
    lines('joined', joined)
    long = [ln for ln in joined if ln.length >= 2*RES]
    lines('length', long)
    edt = ndimage.distance_transform_edt(region) * RES
    narrow = []
    for line in long:
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length, RES)))
        widths = v4.sample_raster(edt, xy, transform)
        if not np.isfinite(widths).any() or 2*np.nanmedian(widths) <= 150:
            narrow.append(line)
    lines('width', narrow)
    extracted = (v5.extract_nms if ridge else v4.extract_lines)(p, valid, transform, keep_all=True)
    if len(extracted) != len(narrow) or any(
            not ln.simplify(RES).equals_exact(s['geom'], 0.) for ln, s in zip(narrow, extracted)):
        raise ValueError('Instrumented branch differs from frozen extractor')
    lines('simplified', [s['geom'] for s in extracted])
    passed = [s for s in extracted if s['nfa_log10'] < 8]
    lines('nfa', [s['geom'] for s in passed])
    if ridge:
        lines('strict', [s['geom'] for s in extracted if s['nfa_log10'] < 0])
    return trace, passed


def strongest(it, rc, voltage, segs, power=False):
    """Max baseline score within the exact all-touched raster tolerance, or -1."""
    ids = sorted((i for i, s in enumerate(segs)
                  if s.get('baseline') is not None and (not power or s['y'] == 'power')),
                 key=lambda j: segs[j]['baseline'])
    if not ids:
        return np.full(len(rc), -1)
    image = rasterio.features.rasterize([(mapping(segs[j]['geom']), rank+1) for rank, j in enumerate(ids)],
                                         out_shape=it['shape'], transform=Affine(*it['transform']),
                                         all_touched=True, dtype='int32')
    ranks = np.zeros(len(rc), dtype=int)
    for cls in (1, 2):
        radius = int(v4.TOL[cls] / RES)
        y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
        disk = (y*y + x*x) * RES**2 <= v4.TOL[cls]**2
        nearby = ndimage.maximum_filter(image, footprint=disk, mode='constant')
        ranks[voltage == cls] = nearby[tuple(rc[voltage == cls].T)]
    return np.asarray([-1] + ids)[ranks]


def summarise(mask, data):
    return {col: int((a & mask).sum()) for col, a in data.items()}


def describe(trace, mask):
    """Coverage may return after linking, so report gross gains and losses."""
    count = {}
    previous = None
    for name in FIELDS:
        covered = trace[name] & mask
        row = dict(hits=int(covered.sum()))
        if previous is not None:
            row.update(lost=int((previous & ~covered).sum()), gained=int((~previous & covered).sum()))
        count[name] = row
        previous = covered
    return count

def audit(it, folder, out):
    aid = it['aid']
    refs, rc, xy, bearings, voltage, roads = reference(it)
    t = tuple(rc.T)
    points = shapely.points(xy)
    parallel, cross = road_context(points, bearings, roads)
    classes = np.select([it['layers']['wc_tree'][t] > 0, it['layers']['wc_crop'][t] > 0],
                        ['tree', 'crop'], 'other')
    scene = load(v5.OUT / 'test_aois' / aid / 'manifest.json')['layers']['sentinel2']
    features = load(folder / f'{aid}.geojson')['features']
    segs = [f['properties'] | {'geom': shape(f['geometry'])} for f in features]
    traces = {}
    union = []
    for name, p in zip(('las', 'pv4', 'power'), maps_for(aid, False)):
        trace, passed = stage_trace(it, p, name == 'las', rc, voltage)
        if name == 'las':
            base = passed
            retained = base
        else:
            retained = v5.dedupe_union(base, passed, it)[len(base):]
        trace['deduplicated'] = pixel_hits(it, v4.rasterise_lines([s['geom'] for s in retained], it), rc, voltage)
        traces[name] = trace
        union.extend(retained)
    if len(segs) != len(union) or not all(a['geom'].equals_exact(b['geom'], 0.) for a, b in zip(segs, union)):
        raise ValueError(f'Candidate union differs for {aid}')
    traces['union'] = {k: np.logical_or.reduce([trace[k] for trace in traces.values()]) for k in FIELDS}
    any_idx = strongest(it, rc, voltage, segs)
    power_idx = strongest(it, rc, voltage, segs, power=True)
    choice = np.where(power_idx >= 0, power_idx, any_idx)
    near = choice >= 0
    if not np.array_equal(near, traces['union']['deduplicated']):
        raise ValueError('Exact candidate coverage failed')
    chosen = [segs[j] for j in choice[near]]
    lines = np.array([s['geom'] for s in chosen], dtype=object)
    along = shapely.line_locate_point(lines, points[near])
    deviations = np.full(len(near), np.nan)
    deviations[near] = bend(bearings[near], direction(lines, along))
    labels = np.full(len(near), 'absent', dtype='U20')
    labels[near] = [s['y'] for s in chosen]
    scores = np.full(len(near), np.nan)
    scores[near] = [s['baseline'] for s in chosen]

    def found(key):
        masks = hits(it, [s for s in segs if s.get(key, 0) >= .5], refs)
        return np.r_[masks[1], masks[2]]

    baseline, moss = found('baseline'), found('moss')
    if not np.array_equal(baseline, [j >= 0 and segs[j]['baseline'] >= .5 for j in any_idx]):
        raise ValueError('Raster attribution disagrees with baseline')
    outcome = np.select([baseline, power_idx >= 0, near], ['hit', 'power', 'other'], 'absent')
    # For represented misses, prefer the strongest power-labelled candidate if available.
    groups = {'all': np.ones(len(near), bool), 'hv': voltage == 1, 'mv': voltage == 2,
              'tree': classes == 'tree', 'crop': classes == 'crop', 'other_cover': classes == 'other',
              'parallel_0_25': parallel <= 25, 'parallel_25_100': (parallel > 25) & (parallel <= 100),
              'no_parallel_100': parallel > 100, 'transverse_25': cross, 'no_transverse_25': ~cross}
    outcomes = {k: outcome == k for k in ('hit', 'power', 'other', 'absent')}
    counts = {k: summarise(sel, outcomes) for k, sel in groups.items()}
    for k in ('power', 'other'):
        sel = outcomes[k]
        counts[k+'_detail'] = dict(n=int(sel.sum()), aligned=int((sel & (deviations <= 20)).sum()),
                                    transverse=int((sel & (deviations >= 60)).sum()),
                                    near_transverse_road=int((sel & cross).sum()),
                                    road_label=int((sel & (labels == 'road')).sum()),
                                    near_cut=int((sel & (scores >= .3)).sum()))
    result = dict(scene=scene['item_id'], date=scene['acquisition_datetime'], outcomes=counts)
    for k, sel in [('all', groups['all']), ('absent', ~near), ('hv', groups['hv'])]:
        result[k] = {branch: describe(steps, sel) for branch, steps in traces.items()}
    result['las_strict_hv'] = int((traces['las']['strict'] & groups['hv']).sum())
    # Export all samples, including repeated map linework, for paired inspection.
    table = dict(x=xy[:, 0], y=xy[:, 1], voltage=voltage, cover=classes, parallel_m=parallel,
                 transverse_road=cross, outcome=outcome, baseline=baseline, moss=moss, idx=choice,
                 label=labels, p=scores, angle=deviations)
    for branch, steps in traces.items():
        table.update({branch+'_'+step: val for step, val in steps.items()})
    with (out / f'{aid}.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(table)
        writer.writerows(zip(*table.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    results = {}
    for it in sorted(v5.load_test_items(), key=lambda it: it['aid'] != 'test_v5_03'):
        aid = it['aid']
        result = audit(it, args.comparison, args.out)
        results[aid] = result
        print(aid, result['outcomes']['all'], result['absent']['union'], flush=True)
    observed = [sum(v['outcomes']['all'][key] for v in results.values())
                for key in ('hit', 'power', 'other', 'absent')]
    if observed != [8207, 12549, 6078, 10582]:
        raise ValueError(f'Different coverage partition {observed}')
    save(args.out / 'losses.json', dict(areas=results, source_sha256=sha(__file__),
                                        elapsed_s=round(time.monotonic()-start, 2)))


if __name__ == '__main__':
    main()
