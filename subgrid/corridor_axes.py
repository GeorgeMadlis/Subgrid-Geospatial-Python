"""Exploratory straight axes after the endpoint experiment. Only the four spent v5 areas.

Fit across gaps using full fragment chords. Compare the LAS layer with the same layer plus
the existing frozen Stage B power predictions. No support coordinates or radar guide the fit.
"""
from __future__ import annotations

from collections import Counter
import itertools

import numpy as np
import shapely
from shapely.geometry import LineString, shape, mapping

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.linear_v4 import sample_raster

OUT = lc.OUT / 'axes'
COSINE = np.cos(np.radians(15))
STRIP_M = 40
STEP_M = 10


def axes(lines, span_m):
    """Use distant, mutually aligned ends to propose straight axes.

    Count unique occupied 10 m bins along each axis. A bin needs a point from an
    aligned fragment within the strip. Overlapping fragments cannot inflate coverage.
    """
    if len(lines) < 2:
        return
    ends = np.array([[ln.coords[0], ln.coords[-1]] for ln in lines])
    chords = ends[:, 1] - ends[:, 0]
    directions = chords / np.maximum(np.linalg.norm(chords, axis=1, keepdims=True), 1)
    samples = [shapely.get_coordinates(shapely.line_interpolate_point(
        ln, np.arange(STEP_M / 2, ln.length, STEP_M))) for ln in lines]
    options = []
    min_extent = lc.N_SPANS * span_m
    # Orient each pair away from the interval between their midpoints.
    centres = ends.mean(1)
    for i, j in itertools.combinations(range(len(lines)), 2):
        delta = centres[j] - centres[i]
        a = ends[i, int(delta @ directions[i] < 0)]
        b = ends[j, int(delta @ directions[j] > 0)]
        length = np.linalg.norm(b - a)
        if length < min_extent:
            continue
        u = (b - a) / length
        if min(abs(directions[i] @ u), abs(directions[j] @ u)) < COSINE:
            continue
        normal = np.array([-u[1], u[0]])
        # Both endpoints must lie in the strip. Also check the actual interior samples.
        aligned = (np.abs(directions @ u) >= COSINE) & (np.abs((ends - a) @ normal).max(1) <= STRIP_M)
        if not (aligned[i] and aligned[j]):
            continue
        n = int(np.ceil(length / STEP_M))
        occupied = np.zeros(n, bool)
        ids = []
        for k in np.flatnonzero(aligned):
            xy = samples[k] - a
            along = xy @ u
            inside = (np.abs(xy @ normal) <= STRIP_M) & (along >= 0) & (along < length)
            if inside.sum() >= 2:
                occupied[(along[inside] // STEP_M).astype(int)] = True
                ids.append(int(k))
        if i not in ids or j not in ids or occupied.mean() < 0.5:
            continue
        gaps = np.diff(np.flatnonzero(np.r_[True, occupied, True])) - 1
        gap = int(gaps.max()) * STEP_M
        if gap > 6 * span_m:
            continue
        attrs = {'fragments': ids, 'length_m': float(length), 'coverage': float(occupied.mean()),
                 'max_gap_m': gap, 'anchors': [i, j]}
        options.append((int(occupied.sum()), attrs, LineString([a, b])))
    used = set()
    for _, attrs, line in sorted(options, key=lambda x: (-x[0], -x[1]['coverage'])):
        if used.isdisjoint(attrs['fragments']):
            used.update(attrs['fragments'])
            yield line, attrs


def main():
    span_m = load(lc.OUT / 'results.json')['span_m']
    rows, inputs = [], {}
    for a in load(las.OUT / 'aois.json')['aois']:
        if a['split'] != 'test_v5':
            continue
        aid = a['aoi_id']
        src = las.ROOT / 'runs' / 'linear-v5' / 'test_segments' / f'{aid}_epsg3301.geojson'
        inputs[aid] = sha(src)
        features = load(src)['features']
        lines = [shape(f['geometry']) for f in features if f['properties']['output'] == 'v5_LAS']
        power = [shape(f['geometry']) for f in features if f['properties']['output'] == 'v5_stageB_power@p0.5']
        if not power or not lines:
            raise ValueError(f'Missing predicted layer for {aid}')
        predictions = [(tag, ln, meta) for tag, fragments in [('LAS', lines), ('union', lines + power)]
                       for ln, meta in axes(fragments, span_m)]
        it = las.load_item(a)
        sups, spans = las.osm_supports(it)
        tower = las.tower_check(it, sups, spans)
        scans, out = {}, []
        for tag, line, meta in predictions:
            if line.wkb not in scans:
                scans[line.wkb] = lc.scan(line, it['s1'])
            runs = list(lc.hv_runs(spans, line))
            xy, _ = las.profile_points(line)
            road = sample_raster(it['maps']['MOSS_max'], xy, it['transform'])
            row = meta | {'map': tag, 'aoi': aid, 'reference': las.seg_truth({'geom': line}, it),
                          'max_hv_spans': max(map(len, runs), default=0),
                          'paired': [lc.paired(r, spans, tower) for r in runs if len(r) >= lc.N_SPANS],
                          'moss_median': float(np.nanmedian(road))} | scans[line.wkb]
            rows.append(row)
            out.append({'type': 'Feature', 'geometry': mapping(line), 'properties': row})
        save(OUT / f'{aid}_epsg3301.geojson', las.jsonable({'type': 'FeatureCollection', 'features': out}))
        print(aid, len(lines), len(power), len(predictions), flush=True)
    save(OUT / 'results.json', las.jsonable({'created_utc': now(), 'source_commit': commit(),
         'endpoint_results_sha256': sha(lc.OUT / 'results.json'), 'segments_sha256': inputs, 'axes': rows}))
    for tag in ('LAS', 'union'):
        group = [r for r in rows if r['map'] == tag]
        print(tag, len(group), Counter(r['reference'] for r in group),
              'ten mapped spans', sum(r['max_hv_spans'] >= lc.N_SPANS for r in group),
              'VV hits', Counter(r['reference'] for r in group if r['narrow_vv']['p'] < .05))


if __name__ == '__main__':
    main()
