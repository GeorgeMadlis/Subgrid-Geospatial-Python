"""Describe the frozen significance filter on released A0 training maps. See tasks/Ridge-Filter.md.

Use the archived candidate flags. Do not construct paths, rank them, or read any other predictions.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median

import numpy as np
import shapely

from subgrid import jepa_stage0 as st
from subgrid.corridor_data import commit, load, now, save, sha

ROOT = st.jc.ROOT
STAGE = ROOT / 'runs/jepa-stage0-20261226'
TRACE = ROOT / 'runs/jepa-stage0-trace-20261226/out'
STAGE_HASH = '8a5889a894588c0306125c866a7ba74dd0e8d7aca332d9c387cf3408d979b919'
TRACE_HASH = 'a7afb33027c545a45d34d1bec801aa4b539891e7f027aa8e85464138f50a2685'


def training_rows(path):
    with path.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['partition'] == 'train' and r['map'] == 'A0']
    keyed = {(r['area'], r['pair']): r for r in rows}
    st.require(len(rows) == len(keyed) == 185, f'Missing or duplicate training pairs in {path}')
    return keyed


def classify(raw, candidate, hits, passed):
    """hits[piece, position] records distances within tolerance after length and width checks."""
    after = hits[passed].any(axis=0)
    if candidate or not raw or after.all():
        return 'other', []
    if not hits.any(axis=0).all():
        return 'before_cut', []
    relevant = np.flatnonzero(hits[:, ~after].any(axis=1)).tolist()
    return ('one_piece' if hits.all(axis=1).any() else 'separate_pieces'), relevant


def describe(pieces):
    if not pieces:
        return {'count': 0}
    return {'count': len(pieces), **{f'median_{k}': float(median(p[k] for p in pieces))
                                    for k in ('length_m', 'n_samples', 'nfa_log10')}}


def summarise(rows, pieces):
    groups = {'all': rows, 'without_1': [r for r in rows if r['component'] != 1]}
    for c in sorted({r['component'] for r in rows}):
        groups[f'component_{c}'] = [r for r in rows if r['component'] == c]
    summary = {}
    for name, spans in groups.items():
        subset = [p for p in pieces if name == 'all' or (name == 'without_1' and p['component'] != 1)
                  or name == f"component_{p['component']}"]
        counts = Counter(r['reason'] for r in spans)
        summary[name] = {'spans': len(spans), 'before_cut': counts['before_cut'],
                         'separate_pieces': counts['separate_pieces'], 'one_piece': counts['one_piece'],
                         'lost_position': describe([p for p in subset if p['lost_position']]),
                         'passed': describe([p for p in subset if p['passed']]),
                         'rejected': describe([p for p in subset if not p['passed']])}
    return summary


def run(out):
    if out.exists():
        raise FileExistsError(out)
    hashes = {}

    def checked(path, expected=None):
        key = str(path.relative_to(ROOT))
        value = sha(path)
        st.require(value == (expected or stage['inputs_sha256'][key]), f'Changed input: {key}')
        hashes[key] = value
        return path

    stage = load(checked(STAGE / 'manifest.json', STAGE_HASH))
    trace = load(checked(TRACE / 'manifest.json', TRACE_HASH))
    st.require(trace['stage0_manifest'] == STAGE_HASH and sha(st.__file__) == stage['source_sha256'],
               'Stage 0 trace or source mismatch')
    saved = training_rows(checked(STAGE / 'spans.csv', stage['outputs_sha256']['spans.csv']))
    flags = training_rows(checked(TRACE / 'trace.csv', trace['trace_sha256']))
    st.require(saved.keys() == flags.keys(), 'Trace pairs differ from Stage 0')
    wp = load(checked(st.jc.WP0 / 'split_manifest.json'))
    refit = load(checked(st.jc.REFIT / 'refit.json'))
    comp = {a: c['component'] for c in wp['components'] for a in c['areas']}
    grids = {a['aoi_id']: a for a in load(checked(st.jc.las.OUT / 'aois.json'))['aois']}
    train = sorted(a for a, part in wp['partition_of_area'].items() if part == 'train')
    rows, pieces = [], []
    with np.load(checked(st.jc.REFIT / 'P_v4_train_oof.npz')) as maps:
        st.require(sorted(maps.files) == train, 'A0 partition mismatch')
        for aid in train:
            meta = wp['areas'][aid]
            item, _ = st.area_inputs(grids[aid], meta, refit, checked)
            args = maps[aid], item['valid'], item['transform']
            pre = st.linear_v5.extract_nms(*args, keep_all=True)
            passed = np.array([p['nfa_log10'] < 0 for p in pre], bool)
            frozen = st.linear_v5.extract_nms(*args, eps_log10=0.)
            st.require([p['geom'].wkb for p in pre if p['nfa_log10'] < 0] == [p['geom'].wkb for p in frozen],
                       f'Filter does not reproduce original pieces: {aid}')
            lines = np.array([p['geom'] for p in pre], object)
            lost = set()
            for span in meta['spans']:
                pair = '-'.join(map(str, sorted(span['nodes'])))
                record, f = saved[aid, pair], flags[aid, pair]
                pts = st.jc.span_points([span])[0]
                hits = shapely.distance(lines[:, None], pts[None, :]) <= stage['search']['tolerance_m']
                for prefix, support in [('pre', hits), ('piece', hits[passed])]:
                    st.require(support.any(axis=0).tolist() == [int(f[f'{prefix}_{j}']) for j in range(3)],
                               f'Position mismatch: {aid}/{pair}/{prefix}')
                raw = int(record['raw_any'])
                st.require(raw == all(int(f[f'branch_{j}']) for j in range(3))
                           and int(record['extracted_any']) == hits[passed].any(axis=0).all()
                           and int(record['extracted_one']) == hits[passed].all(axis=1).any()
                           and int(record['component']) == comp[aid], f'Archive mismatch: {aid}/{pair}')
                reason, ids = classify(raw, int(record['candidate']), hits, passed)
                lost.update(ids)
                rows.append(dict(area=aid, pair=pair, component=comp[aid], reason=reason, pieces=ids))
            for i, p in enumerate(pre):
                pieces.append(dict(area=aid, component=comp[aid], piece=i, passed=bool(passed[i]),
                                   lost_position=i in lost, length_m=p['geom'].length,
                                   n_samples=int(p['n_samples']), nfa_log10=float(p['nfa_log10'])))
    st.require(len(rows) == len(saved) == len({(r['area'], r['pair']) for r in rows}), 'Pair mismatch')
    summary = summarise(rows, pieces)
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'detail.json', {'spans': rows, 'pieces': pieces})
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
                               'inputs_sha256': hashes, 'detail_sha256': sha(out / 'detail.json'), 'summary': summary})
    for name, row in summary.items():
        print(name, row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
