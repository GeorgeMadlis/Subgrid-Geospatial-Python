"""Where does the frozen extraction lose spans with a strong A0 response? See tasks/Strong-Span-Trace.md.

    python -B -m subgrid.strong_trace --out runs/<new-directory>

Descriptive, A0 seed 0 only, training and inner partitions. No path is built or ranked and no setting is
changed. The significance cut is evaluated only as frozen (log10 NFA < 0). Outer rows and other arms are
filtered out of the saved CSVs on reading; their maps are never opened.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import shapely

from subgrid import jepa_stage0 as st
from subgrid import ridge_filter as rf
from subgrid.corridor_data import commit, load, now, save, sha

ROOT = st.jc.ROOT
MEASURES = ROOT / 'runs/never-found-20261230/measure/measures.csv'
MEASURES_HASH = 'ab7226682e1cfbe5922df394afe189466daa38531663a15e2f7546c6502aad10'
PARTS = {'train': 'P_v4_train_oof.npz', 'inner_val': 'P_v4_inner_val.npz'}
# Order of the frozen pipeline at one position. `high` (a cell >= 0.6 inside the disc) is not required:
# hysteresis keeps a >= 0.4 cell connected to a >= 0.6 cell anywhere.
STEPS = ('valid', 'low', 'region', 'mask', 'branch', 'pre', 'piece')


def populations(rows):
    """The planned population and its two descriptive comparisons, from never-found measures.csv rows."""
    def pick(group, never):
        return [r['key'] for r in rows if r['group'] == group and r['never_found'] == str(never)
                and r['strong_A0_s0'] == 'True']
    return {'G2_strong_never_found': pick('G2', True), 'G2_strong_found': pick('G2', False),
            'G1_strong_never_found': pick('G1', True)}


def first_loss(flags):
    """Span-level first loss from Stage 0 flags."""
    f = {k: int(flags[k]) for k in ('raw_any', 'raw_one', 'extracted_any', 'extracted_one', 'candidate')}
    if f['candidate']:
        return 'candidate'
    if not f['raw_any']:
        return 'no_raw_branch'
    if not f['extracted_any']:
        return 'lost_in_extraction'
    if not f['extracted_one']:
        return 'separate_extracted_pieces'
    return 'other'


def position_step(trace_row, j):
    """First step of the frozen pipeline that position j fails, from the saved trace; 'kept' if none."""
    if int(trace_row[f'valid_{j}']) == 0:
        return 'valid'
    for step in STEPS[1:]:
        if int(trace_row[f'{step}_{j}']) == 0:
            return step
    return 'kept'


def piece_stats(pieces):
    if not pieces:
        return {'count': 0}
    return {'count': len(pieces), **{f'median_{k}': float(median(p[k] for p in pieces))
                                    for k in ('length_m', 'n_samples', 'nfa_log10')},
            'min_nfa_log10': float(min(p['nfa_log10'] for p in pieces)),
            'max_length_m': float(max(p['length_m'] for p in pieces))}


def rows_for(path, keep):
    with path.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['map'] == 'A0' and r['partition'] in PARTS]
    keyed = {f"{r['area']}:{r['pair']}": r for r in rows}
    st.require(len(rows) == len(keyed) == 247, f'Missing or duplicate A0 pairs in {path}')
    return {k: keyed[k] for k in keep}


def run(out):
    st.require(not out.exists(), f'Choose a new directory: {out}')
    hashes = {}

    def checked(path, expected=None):
        key = str(path.relative_to(ROOT))
        value = sha(path)
        st.require(value == (expected or stage['inputs_sha256'][key]), f'Changed input: {key}')
        hashes[key] = value
        return path

    stage = load(checked(rf.STAGE / 'manifest.json', rf.STAGE_HASH))
    trace = load(checked(rf.TRACE / 'manifest.json', rf.TRACE_HASH))
    st.require(trace['stage0_manifest'] == rf.STAGE_HASH and sha(st.__file__) == stage['source_sha256'],
               'Stage 0 trace or source mismatch')
    with checked(MEASURES, MEASURES_HASH).open(newline='') as stream:
        measures = list(csv.DictReader(stream))
    pops = populations(measures)
    st.require(len(pops['G2_strong_never_found']) == 26, 'Planned population is not 26 spans')
    wanted = sorted({k for keys in pops.values() for k in keys})
    saved = rows_for(checked(rf.STAGE / 'spans.csv', stage['outputs_sha256']['spans.csv']), wanted)
    flags = rows_for(checked(rf.TRACE / 'trace.csv', trace['trace_sha256']), wanted)
    wp = load(checked(st.jc.WP0 / 'split_manifest.json'))
    refit = load(checked(st.jc.REFIT / 'refit.json'))
    grids = {a['aoi_id']: a for a in load(checked(st.jc.las.OUT / 'aois.json'))['aois']}
    tol = stage['search']['tolerance_m']
    spans_out = {}
    for part, name in PARTS.items():
        areas = sorted({k.split(':')[0] for k in wanted if saved[k]['partition'] == part})
        with np.load(checked(st.jc.REFIT / name)) as maps:
            for aid in areas:
                meta = wp['areas'][aid]
                item, _ = st.area_inputs(grids[aid], meta, refit, checked)
                p = maps[aid]
                args = p, item['valid'], item['transform']
                raw = [b['geom'] for b in st.linear_v5.extract_nms(*args, use_nfa=False)]
                pre = st.linear_v5.extract_nms(*args, keep_all=True)
                passed = np.array([q['nfa_log10'] < 0 for q in pre], bool)
                frozen = st.linear_v5.extract_nms(*args, eps_log10=0.)
                st.require([q['geom'].wkb for q in pre if q['nfa_log10'] < 0] == [q['geom'].wkb for q in frozen],
                           f'Filter does not reproduce the frozen pieces: {aid}')
                lines = np.array([q['geom'] for q in pre], object)
                raw_lines = np.array(raw, object)
                for span in meta['spans']:
                    key = f"{aid}:{'-'.join(map(str, sorted(span['nodes'])))}"
                    if key not in saved:
                        continue
                    record, f = saved[key], flags[key]
                    pts = st.jc.span_points([span])[0]
                    hits = (shapely.distance(lines[:, None], pts[None, :]) <= tol) if len(lines) \
                        else np.zeros((0, 3), bool)
                    for prefix, support in [('pre', hits), ('piece', hits[passed])]:
                        st.require(support.any(axis=0).tolist() == [bool(int(f[f'{prefix}_{j}'])) for j in range(3)],
                                   f'Position mismatch: {key}/{prefix}')
                    st.require(int(record['extracted_any']) == hits[passed].any(axis=0).all()
                               and int(record['extracted_one']) == hits[passed].all(axis=1).any(),
                               f'Archive mismatch: {key}')
                    reason, ids = rf.classify(int(record['raw_any']), int(record['candidate']), hits, passed)
                    dist = shapely.distance(raw_lines[:, None], pts[None, :]).min(axis=0) if len(raw_lines) \
                        else np.full(3, np.inf)
                    steps = [position_step(f, j) for j in range(3)]
                    lost = [j for j in range(3) if steps[j] != 'kept']
                    near_lost = [i for i in range(len(pre)) if not passed[i] and hits[i, lost].any()]
                    spans_out[key] = {
                        'key': key, 'partition': part, 'area': aid, 'first_loss': first_loss(record),
                        'cut_reason': reason, 'position_steps': steps,
                        'peaks': [float(f[f'peak_{j}']) if f[f'peak_{j}'] != '' else None for j in range(3)],
                        'nearest_raw_branch_m': [float(d) for d in dist],
                        'rejected_near_lost': [{'length_m': float(pre[i]['geom'].length),
                                                'n_samples': int(pre[i]['n_samples']),
                                                'nfa_log10': float(pre[i]['nfa_log10']),
                                                'positions': hits[i].astype(int).tolist()} for i in near_lost],
                        'one_rejected_piece_reaches_all': bool(hits[~passed].all(axis=1).any()) if len(hits) else False}
    st.require(sorted(spans_out) == wanted, 'Not every planned span was traced')
    # Training reasons must match the saved Ridge-Filter detail.
    detail = load(rf.ROOT / 'runs/ridge-filter-20261226/detail.json')
    old = {f"{r['area']}:{r['pair']}": r['reason'] for r in detail['spans']}
    for key, s in spans_out.items():
        if s['partition'] == 'train':
            st.require(old[key] == s['cut_reason'], f'Ridge-Filter reason differs: {key}')
    summary = {}
    for name, keys in pops.items():
        rows = [spans_out[k] for k in keys]
        summary[name] = {
            'spans': len(rows),
            'first_loss': dict(Counter(r['first_loss'] for r in rows)),
            'cut_reason': dict(Counter(r['cut_reason'] for r in rows)),
            'position_steps': dict(Counter(s for r in rows for s in r['position_steps'])),
            'one_rejected_piece_reaches_all': sum(r['one_rejected_piece_reaches_all'] for r in rows),
            'rejected_near_lost': piece_stats([q for r in rows for q in r['rejected_near_lost']]),
        }
    out.mkdir(parents=True)
    save(out / 'detail.json', {'spans': [spans_out[k] for k in wanted], 'populations': pops})
    save(out / 'summary.json', {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
                               'inputs_sha256': hashes, 'detail_sha256': sha(out / 'detail.json'),
                               'summary': summary})
    for name, row in summary.items():
        print(name, row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
