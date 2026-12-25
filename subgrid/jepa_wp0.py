"""WP0 for the JEPA pilot: link areas by shared corridor systems, split whole components, freeze inputs.

See tasks/JEPA-WP0.md and the research plan 03_Disciplines/JEPA_Power_Line_Detection_Plan.md#wp0.

Commands (run from the repository root)
  build   --out DIR   graph, components, fold audit, partitions, weak labels, eligible spans and costs

Every rule below is fixed in this file before it runs. No model output or score enters the split.
Only OSM geometry, tags and identifiers, area footprints and the 2025 optical validity mask are read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
import rasterio
import shapely
from shapely.geometry import LineString, box

from subgrid.corridor_data import TO_M, commit, load, now, save, sha, voltage_kv

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / 'runs' / 'moss-las' / 'aois.json'
FRESH = [ROOT / 'runs' / 'power-hv-20261221' / 'fresh', ROOT / 'runs' / 'power-hv-20261222' / 'fresh']
REVIEW = ROOT / 'runs' / 'tower-placement' / 'review'

RULES = {
    'context_halo_m': 1000.0,          # 640 m crop plus preprocessing and resampling halos, rounded up
    'power_ways': ['line', 'minor_line', 'cable'],
    'name_and_ref_ways': ['line'],     # refs and names of distribution lines are too generic to link areas
    'partition_targets': {'train': 0.6, 'inner_val': 0.2, 'outer': 0.2},
    'partition_seed': 20261225,
    'balance_on': 'eligible high-voltage spans; components without any are then balanced by area count',
    'positive_m': 15.0,                # cells within 15 m of an OSM overhead line of known voltage >= 110 kV
    'ignore_m': 100.0,                 # the rest of the band to 100 m, and 100 m around ambiguous references
    'ambiguous': 'power=line or minor_line with no parseable voltage, and power=cable',
    'valid': '2025 B02, B03, B04 and B08 digital numbers > 0 and SCL in 4-7 (7 flagged uncertain)',
    'eligible_span': 'unique unordered pair of consecutive OSM supports on a way with known voltage >= 110 kV; '
                     'both supports and the midpoint inside the area and on valid cells',
    'long_run_spans': 10,
}
LABEL_CODES = {'positive': 1, 'negative': 0, 'ignore': -1, 'invalid': -2}


# ---------- areas ----------

def areas():
    """All areas with saved OSM power data: the 43-area registry and the two fresh cohorts."""
    out = []
    for a in load(REGISTRY)['aois']:
        out.append({'aoi_id': a['aoi_id'], 'split': a['split'], 'bounds': a['bounds'], 'dir': a['dir'],
                    'fold': a.get('fold'), 'transform': a['transform'], 'shape': a['shape']})
    for cohort in FRESH:
        for a in load(cohort / 'cohort.json')['aois']:
            out.append({'aoi_id': a['aoi_id'], 'split': a['split'] + '_' + cohort.parent.name[-4:],
                        'bounds': a['bounds'], 'dir': str(cohort / 'aois' / a['aoi_id']), 'fold': None})
    ids = [a['aoi_id'] for a in out]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate area IDs across registries')
    return out


def osm(a):
    return load(Path(a['dir']) / 'osm' / 'overpass_power.json')['elements']


# ---------- identifiers ----------

def ref_tokens(tags):
    """Individual line references, e.g. '503;037;108B' -> {'503', '037', '108B'}, 'L037' -> '037'."""
    out = set()
    for part in re.split(r'[;,]', str(tags.get('ref', ''))):
        token = part.strip().upper().replace(' ', '')
        token = re.sub(r'^L(?=\d)', '', token)
        if re.search(r'\d', token):
            out.add(token)
    return out


def name_pairs(tags):
    """Endpoint pairs from line names, e.g. 'Sindi — Harku & Kullamaa — Lihula 330 kV'."""
    name = str(tags.get('name', '')).lower()
    name = re.sub(r'\d+([.,]\d+)?\s*(kv|kw)\b', ' ', name)
    out = set()
    for part in re.split(r'[&;,/]|\band\b|\bja\b', name):
        ends = [re.sub(r'[^\w ]', '', e).strip() for e in re.split(r'\s[—–-]\s|—|–', part)]
        ends = [re.sub(r'\s+', ' ', e) for e in ends if e and not e.isdigit()]
        if len(ends) == 2 and ends[0] != ends[1]:
            out.add(tuple(sorted(ends)))
    return out


def power_index(elements):
    """Way, support and system identifiers of power ways in one OSM snapshot."""
    nodes = {e['id']: e for e in elements if e['type'] == 'node'}
    ways, supports, refs, names = {}, set(), defaultdict(set), defaultdict(set)
    for w in (e for e in elements if e['type'] == 'way'):
        tags = w.get('tags', {})
        if tags.get('power') not in RULES['power_ways']:
            continue
        ways[w['id']] = w
        for n in w.get('nodes', []):
            if nodes.get(n, {}).get('tags', {}).get('power') in ('tower', 'pole'):
                supports.add(n)
        if tags.get('power') in RULES['name_and_ref_ways']:
            for t in ref_tokens(tags):
                refs[t].add(w['id'])
            for p in name_pairs(tags):
                names[p].add(w['id'])
    return nodes, ways, supports, refs, names


# ---------- graph ----------

class Union:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def link_areas(items, index):
    """Every pair of areas that shares a footprint halo, way, support, line reference or endpoint pair."""
    links = []
    halo = RULES['context_halo_m']
    boxes = {a['aoi_id']: box(*a['bounds']).buffer(halo, join_style='mitre') for a in items}
    ids = [a['aoi_id'] for a in items]
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            evidence = {}
            if boxes[x].intersects(boxes[y]):
                evidence['footprint'] = round(boxes[x].intersection(boxes[y]).area / 1e6, 3)
            _, wx, sx, rx, nx = index[x]
            _, wy, sy, ry, ny = index[y]
            if set(wx) & set(wy):
                evidence['ways'] = sorted(set(wx) & set(wy))[:20]
            if sx & sy:
                evidence['supports'] = len(sx & sy)
            if set(rx) & set(ry):
                evidence['refs'] = sorted(set(rx) & set(ry))
            if set(nx) & set(ny):
                evidence['names'] = [' — '.join(p) for p in sorted(set(nx) & set(ny))]
            if evidence:
                # A reference or name match with no shared way, support or footprint is joined but listed for review.
                evidence['review'] = not ({'footprint', 'ways', 'supports'} & set(evidence))
                links.append({'a': x, 'b': y, **evidence})
    return links


def components(items, links):
    u = Union([a['aoi_id'] for a in items])
    for link in links:
        u.join(link['a'], link['b'])
    groups = defaultdict(list)
    for a in items:
        groups[u.find(a['aoi_id'])].append(a['aoi_id'])
    return sorted((sorted(v) for v in groups.values()), key=lambda v: v[0])


# ---------- labels, validity and spans ----------

def grid(a):
    t = a['transform']
    h, w = a['shape']
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    return np.column_stack([(t[2] + (cols + 0.5) * t[0]).ravel(), (t[5] + (rows + 0.5) * t[4]).ravel()]), (h, w)


def valid_mask(a):
    d = Path(a['dir'])
    with rasterio.open(d / 's2.tif') as src:
        names = src.descriptions
        bands = src.read([names.index(b) + 1 for b in ('B02', 'B03', 'B04', 'B08')])
    with rasterio.open(d / 'SCL.tif') as src:
        scl = src.read(1)
    if bands.shape[1:] != tuple(a['shape']) or scl.shape != tuple(a['shape']):
        raise ValueError(f"Grid mismatch in {a['aoi_id']}")
    return (bands > 0).all(0) & (scl >= 4) & (scl <= 7), scl == 7


def way_line(w, nodes):
    pts = [TO_M(nodes[n]['lon'], nodes[n]['lat']) for n in w.get('nodes', []) if n in nodes]
    return LineString(pts) if len(pts) >= 2 else None


def weak_labels(a, elements, valid):
    nodes, ways, _, _, _ = power_index(elements)
    hv, ambiguous = [], []
    for w in ways.values():
        tags = w.get('tags', {})
        line = way_line(w, nodes)
        if line is None:
            continue
        kv = voltage_kv(tags)
        if tags.get('power') == 'cable' or kv is None:
            ambiguous.append(line)
        elif kv >= 110 and tags.get('power') == 'line':
            hv.append(line)
    xy, shape = grid(a)
    pts = shapely.points(xy)
    y = np.zeros(len(xy), np.int8)
    if ambiguous:
        y[shapely.distance(pts, shapely.union_all(ambiguous)) <= RULES['ignore_m']] = -1
    if hv:
        d = shapely.distance(pts, shapely.union_all(hv))
        y[d <= RULES['ignore_m']] = -1
        y[d <= RULES['positive_m']] = 1
    y = y.reshape(shape)
    y[~valid] = -2
    return y


def eligible_spans(a, elements, valid):
    nodes, ways, _, _, _ = power_index(elements)
    t = a['transform']
    region = box(*a['bounds'])

    def on_valid(xy):
        c, r = int((xy[0] - t[2]) // t[0]), int((xy[1] - t[5]) // t[4])
        return 0 <= r < valid.shape[0] and 0 <= c < valid.shape[1] and bool(valid[r, c])

    seen, spans = set(), []
    for w in ways.values():
        tags = w.get('tags', {})
        kv = voltage_kv(tags)
        if tags.get('power') != 'line' or kv is None or kv < 110:
            continue
        refs = w.get('nodes', [])
        run = []
        for r0, r1 in zip(refs[:-1], refs[1:]):
            n0, n1 = nodes.get(r0), nodes.get(r1)
            ok = (n0 is not None and n1 is not None
                  and n0.get('tags', {}).get('power') in ('tower', 'pole')
                  and n1.get('tags', {}).get('power') in ('tower', 'pole'))
            if ok:
                x0, x1 = np.array(TO_M(n0['lon'], n0['lat'])), np.array(TO_M(n1['lon'], n1['lat']))
                mid = (x0 + x1) / 2
                ok = all(region.contains(shapely.Point(*p)) and on_valid(p) for p in (x0, mid, x1))
            key = tuple(sorted((r0, r1)))
            if ok and key not in seen:
                seen.add(key)
                run.append({'way': w['id'], 'nodes': list(key), 'kv': kv, 'm': float(np.linalg.norm(x1 - x0)),
                            'a': x0.tolist(), 'b': x1.tolist()})
            elif run:
                spans.append(run)
                run = []
        if run:
            spans.append(run)
    out = []
    for run in spans:
        stratum = 'long' if len(run) >= RULES['long_run_spans'] else 'short'
        out.extend(dict(s, stratum=stratum) for s in run)
    return out


def line_systems(index, members, per_area):
    """Distinct >= 110 kV line systems with eligible spans: ways joined by shared supports, refs or endpoint names."""
    keys, owner = [], {}
    for aid in members:
        keys.extend({s['way'] for s in per_area[aid]['spans']})
    u = Union(set(keys))
    for aid in members:
        nodes, ways, _, refs, names = index[aid]
        for wid in set(keys) & set(ways):
            w = ways[wid]
            tokens = [('s', n) for n in w.get('nodes', []) if nodes.get(n, {}).get('tags', {}).get('power')
                      in ('tower', 'pole')]
            tokens += [('r', t) for t in ref_tokens(w.get('tags', {}))]
            tokens += [('n', p) for p in name_pairs(w.get('tags', {}))]
            for tok in tokens:
                if tok in owner:
                    u.join(owner[tok], wid)
                else:
                    owner[tok] = wid
    return len({u.find(k) for k in set(keys)})


# ---------- partitions ----------

def assign(comps, hv_spans, n_areas):
    """Deterministic greedy assignment of whole components by deficit against the target shares."""
    targets = RULES['partition_targets']
    rng = random.Random(RULES['partition_seed'])
    order = list(range(len(comps)))
    rng.shuffle(order)
    with_hv = sorted((i for i in order if hv_spans[i] > 0), key=lambda i: -hv_spans[i])
    without = [i for i in order if hv_spans[i] == 0]
    result, load_hv, load_n = {}, Counter(), Counter()
    total_hv, total_n = sum(hv_spans), sum(n_areas)
    for i in with_hv:
        part = max(targets, key=lambda p: (targets[p] * total_hv - load_hv[p], -list(targets).index(p)))
        result[i] = part
        load_hv[part] += hv_spans[i]
        load_n[part] += n_areas[i]
    for i in without:
        part = max(targets, key=lambda p: (targets[p] * total_n - load_n[p], -list(targets).index(p)))
        result[i] = part
        load_n[part] += n_areas[i]
    return result


# ---------- review rate ----------

def training_review_rate(train_ids, valid_km2):
    """Saved MOSS top-tenth path km per valid km2 over the training areas only."""
    km = 0.0
    for aid in train_ids:
        for f in load(REVIEW / f'{aid}_epsg3301.geojson')['features']:
            if f['properties'].get('moss_review'):
                km += f['properties']['length'] / 1000
    area = sum(valid_km2[a] for a in train_ids)
    return km / area, km, area


# ---------- build ----------

def build(out):
    items = areas()
    index = {a['aoi_id']: power_index(osm(a)) for a in items}
    links = link_areas(items, index)
    comps = components(items, links)
    by_id = {a['aoi_id']: a for a in items}

    dev_comps, record_comps = [], []
    for k, members in enumerate(comps):
        splits = Counter(by_id[m]['split'] for m in members)
        folds = sorted({by_id[m]['fold'] for m in members if by_id[m]['split'] == 'dev'})
        row = {'component': k, 'areas': members, 'splits': dict(splits), 'dev_folds': folds,
               'fold_leak': len(folds) > 1,
               'linked_to_examined_test': bool(set(splits) - {'dev'}) and 'dev' in splits}
        record_comps.append(row)
        if 'dev' in splits:
            dev_comps.append(row)

    # Per-area frozen inputs for development areas only.
    per_area, labels, valid_km2 = {}, {}, {}
    for a in items:
        if a['split'] != 'dev':
            continue
        aid = a['aoi_id']
        d = Path(a['dir'])
        els = osm(a)
        valid, uncertain = valid_mask(a)
        y = weak_labels(a, els, valid)
        spans = eligible_spans(a, els, valid)
        labels[aid] = y
        valid_km2[aid] = float(valid.sum()) * 1e-4
        per_area[aid] = {
            'inputs_sha256': {n: sha(d / n) for n in ('s2.tif', 'SCL.tif', 's2_multiyear.npz',
                                                       'osm/overpass_power.json')},
            'valid_cells': int(valid.sum()), 'uncertain_cells': int((uncertain & valid).sum()),
            'valid_km2': valid_km2[aid],
            'cells': {k: int((y == v).sum()) for k, v in LABEL_CODES.items()},
            'eligible_spans': {'long': sum(s['stratum'] == 'long' for s in spans),
                               'short': sum(s['stratum'] == 'short' for s in spans)},
            'spans': spans}

    hv = [sum(sum(per_area[m]['eligible_spans'].values()) for m in c['areas'] if m in per_area)
          for c in dev_comps]
    n_areas = [sum(m in per_area for m in c['areas']) for c in dev_comps]
    parts = assign(dev_comps, hv, n_areas)
    partition = {}
    for i, c in enumerate(dev_comps):
        c['partition'] = parts[i]
        c['eligible_hv_spans'] = hv[i]
        for m in c['areas']:
            if m in per_area:
                partition[m] = parts[i]

    summary = {}
    for p in RULES['partition_targets']:
        members = sorted(m for m, q in partition.items() if q == p)
        cells = Counter()
        for m in members:
            cells.update(per_area[m]['cells'])
        summary[p] = {'areas': members, 'components': sum(c['partition'] == p for c in dev_comps),
                      'components_with_hv': sum(c['partition'] == p and c['eligible_hv_spans'] > 0
                                                for c in dev_comps),
                      'hv_line_systems': line_systems(index, members, per_area),
                      'eligible_spans': {s: sum(per_area[m]['eligible_spans'][s] for m in members)
                                         for s in ('long', 'short')},
                      'cells': dict(cells), 'valid_km2': round(sum(valid_km2[m] for m in members), 3)}

    train = summary['train']['areas']
    rate, km, km2 = training_review_rate(train, valid_km2)
    lengths = [s['m'] for m in train for s in per_area[m]['spans']]
    costs = {'review_km_per_valid_km2': rate, 'review_km': km, 'train_valid_km2': km2,
             'mean_hv_span_m': float(np.mean(lengths)), 'n_train_spans': len(lengths),
             'note': 'Saved MOSS top-tenth shortlist of v5 LAS paths, training areas only. Span length from '
                     'eligible training spans. Use for the linker gap and the review budget in WP1.'}

    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'weak_labels.npz', **labels)
    old_folds = Counter((by_id[m]['fold'], partition[m]) for m in partition)
    manifest = {
        'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
        'registry_sha256': sha(REGISTRY), 'fresh_cohorts_sha256': {str(c.relative_to(ROOT)): sha(c / 'cohort.json')
                                                                   for c in FRESH},
        'rules': RULES, 'label_codes': LABEL_CODES, 'weak_labels_sha256': sha(out / 'weak_labels.npz'),
        'areas_in_graph': Counter(a['split'] for a in items), 'links': links,
        'components': record_comps, 'partitions': summary, 'partition_of_area': partition,
        'old_fold_by_partition': {f'{f}->{p}': n for (f, p), n in sorted(old_folds.items(), key=str)},
        'costs': costs, 'areas': per_area}
    save(out / 'split_manifest.json', json.loads(json.dumps(manifest, default=lambda v: v.item()
                                                            if hasattr(v, 'item') else str(v))))
    report(manifest)


def report(m):
    print('areas in graph', dict(m['areas_in_graph']), 'links', len(m['links']),
          'components', len(m['components']))
    for link in m['links']:
        kinds = [k for k in ('footprint', 'ways', 'supports', 'refs', 'names') if k in link]
        print(' link', link['a'], link['b'], kinds, link.get('refs', ''), link.get('names', ''),
              'REVIEW' if link['review'] else '')
    for c in m['components']:
        if len(c['areas']) > 1:
            print(' component', c['component'], c['areas'], 'folds', c['dev_folds'],
                  'LEAK' if c['fold_leak'] else '', 'TEST-LINKED' if c['linked_to_examined_test'] else '')
    for p, s in m['partitions'].items():
        print(p, {k: v for k, v in s.items() if k != 'areas'}, s['areas'])
    print('costs', {k: v for k, v in m['costs'].items() if k != 'note'})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build').add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.out)


if __name__ == '__main__':
    main()
