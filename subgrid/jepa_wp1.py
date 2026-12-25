"""WP1 pilot, local side: stage the frozen bundle from WP0 and score the worker's inner-validation output.

See tasks/JEPA-WP1.md and the research plan 03_Disciplines/JEPA_Power_Line_Detection_Plan.md#wp1-feasibility.

Commands (run from the repository root)
  stage  --wp0 DIR --out DIR      bundle (training and inner-validation inputs, training labels only) and protocol
  score  --stage DIR --result DIR G1 screen: average precision by inner-validation component, diagnostics, controls
  seeds  --stage DIR --results DIR...  seed-rerun summary against the rule in SEED_RULE (score each run first)

The worker (subgrid/jepa_wp1_worker.py) trains and probes. Inner-validation labels and outer-partition inputs
never enter the bundle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from sklearn.metrics import average_precision_score

from subgrid import jepa_wp1_worker as worker
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.jepa_wp0 import areas, valid_mask

WP0_MANIFEST_SHA256 = 'e71acba27324ae22d7fa6861605224e23051d68ffea7b5124978a420fcb3baea'
WP0_LABELS_SHA256 = '3c19b988d1d6291aff4b93b4827295b576c152e1ca9b5ed97952453259c433fb'

G1 = {
    'measure': 'average precision against WP0 weak high-voltage labels (1 vs 0; -1 and -2 excluded) on '
               'inner-validation cells, averaged equally over inner-validation components with both classes',
    'latent_arms': ['jepa', 'dense'],
    'simple_probes': ['raw_contrast', 'random'],
    'viable': 'finite, no collapse, leak check passed and error below the mean, position and shuffled controls at '
              'the final update; and mean AP strictly above both simple probes',
    'report': 'paired difference from the pixel arm by component, even if negative; single seed, screen only',
    'not_in_pilot': ['matched supervised model (full development comparison)',
                     'heads for other linear structures (labels not frozen in WP0)'],
}


SEED_RULE = {
    'seeds': [17, 18, 19, 20, 21],
    'varies': 'encoder, predictor and random-encoder initialisation, and the training crop and mask stream; '
              'data, normalisation, diagnostic batch, reference crops, probe recipe and scoring fixed',
    'holds': 'dense JEPA passes the diagnostics and has mean AP above both simple probes of the same seed in at '
             'least 4 of the 5 seeds, and its mean over seeds of (dense - better simple probe) is positive',
    'report': 'per-seed table; mean and SD over seeds by arm; paired differences dense-raw, dense-random, '
              'dense-pixel, jepa-pixel and dense-jepa by seed and component; seed 17 against the first run, '
              'which shows MPS run-to-run variation',
    'decided': '2026-12-25, before any seed beyond 17 was fitted; user asked for a five-seed rerun',
}


def reflectance(a):
    """2025 B02, B03, B04, B08 reflectance with the recorded offset; invalid cells NaN."""
    d = Path(a['dir'])
    off = load(d / 'manifest.json')['layers']['sentinel2']['boa_offset']
    with rasterio.open(d / 's2.tif') as src:
        names = src.descriptions
        dn = src.read([names.index(b) + 1 for b in worker.CFG['bands']]).astype(np.float64)
    valid, uncertain = valid_mask(a)
    r = (dn + off) / 10000.0
    r[:, ~valid] = np.nan
    return r, valid, int(off)


def stage(wp0, out, seeds=None):
    if sha(wp0 / 'split_manifest.json') != WP0_MANIFEST_SHA256 or sha(wp0 / 'weak_labels.npz') != WP0_LABELS_SHA256:
        raise SystemExit('WP0 outputs differ from the frozen manifest')
    m = load(wp0 / 'split_manifest.json')
    part = m['partition_of_area']
    by_id = {a['aoi_id']: a for a in areas()}
    train = sorted(a for a, p in part.items() if p == 'train')
    inner = sorted(a for a, p in part.items() if p == 'inner_val')
    for aid in train + inner:
        d = Path(by_id[aid]['dir'])
        for n, h in m['areas'][aid]['inputs_sha256'].items():
            if sha(d / n) != h:
                raise SystemExit(f'Input changed since WP0: {aid}/{n}')

    refl, valid, offsets = {}, {}, {}
    for aid in train + inner:
        refl[aid], valid[aid], offsets[aid] = reflectance(by_id[aid])
    stack = np.concatenate([refl[a][:, valid[a]] for a in train], axis=1)
    mean, std = stack.mean(1), stack.std(1)
    labels = np.load(wp0 / 'weak_labels.npz')
    bundle = {}
    for aid in train + inner:
        z = (refl[aid] - mean[:, None, None]) / std[:, None, None]
        bundle[f'x_{aid}'] = np.nan_to_num(z, nan=0.0).astype(np.float32)
        bundle[f'v_{aid}'] = valid[aid]
    for aid in train:
        bundle[f'y_{aid}'] = labels[aid]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'data.npz', **bundle)

    inner_comps = [c for c in m['components'] if c.get('partition') == 'inner_val']
    meta = {'areas': train + inner, 'train': train, 'inner': inner,
            'inner_components': [[a for a in c['areas'] if a in inner] for c in inner_comps]}
    protocol = {
        'created_utc': now(), 'source_commit': commit(), 'local_sha256': sha(__file__),
        'worker_sha256': sha(worker.__file__), 'data_sha256': sha(out / 'data.npz'),
        'wp0': {'dir': str(wp0), 'manifest_sha256': WP0_MANIFEST_SHA256, 'labels_sha256': WP0_LABELS_SHA256},
        'cfg': json.loads(json.dumps(worker.CFG)), 'g1': G1, 'bundle': meta,
        'seeds': seeds or [], 'seed_rule': SEED_RULE if seeds else None,
        'normalisation': {'fitted_on': 'training-partition valid cells', 'mean': mean.tolist(), 'std': std.tolist(),
                          'reflectance': '(DN + boa_offset) / 10000', 'boa_offsets': sorted(set(offsets.values())),
                          'invalid_fill': 0.0},
        'inner_component_ids': [c['component'] for c in inner_comps],
        'excluded': {'outer_areas': sorted(a for a, p in part.items() if p == 'outer'),
                     'inner_val_labels': 'kept on the staging machine for scoring'},
    }
    save(out / 'protocol.json', protocol)
    print('train', len(train), 'inner', len(inner), 'components', meta['inner_components'])
    print('normalisation mean', np.round(mean, 4), 'std', np.round(std, 4))
    print('data', protocol['data_sha256'], 'worker', protocol['worker_sha256'])


def component_ap(probs, labels, comps):
    """AP by component over trimmed-grid cells labelled 1 or 0, and the mean over components with both classes."""
    rows, used = [], []
    for k, members in comps:
        p = np.concatenate([probs[a].ravel() for a in members])
        y = np.concatenate([worker.even(labels[a]).ravel() for a in members])
        lab = (y == 0) | (y == 1)
        npos, nneg = int((y[lab] == 1).sum()), int((y[lab] == 0).sum())
        ap = float(average_precision_score(y[lab], p[lab])) if npos and nneg else None
        rows.append({'component': k, 'areas': members, 'positive': npos, 'negative': nneg, 'ap': ap,
                     'prevalence': npos / max(npos + nneg, 1)})
        if ap is not None:
            used.append(ap)
    return rows, (float(np.mean(used)) if used else None)


def score(stage_dir, result_dir):
    protocol = load(stage_dir / 'protocol.json')
    res = load(result_dir / 'result.json')
    if res['protocol_sha256'] != sha(stage_dir / 'protocol.json'):
        raise SystemExit('Result was produced under a different protocol')
    if res['inner_val_probs_sha256'] != sha(result_dir / 'inner_val_probs.npz'):
        raise SystemExit('Probability file differs from the worker record')
    wp0 = Path(protocol['wp0']['dir'])
    if sha(wp0 / 'weak_labels.npz') != protocol['wp0']['labels_sha256']:
        raise SystemExit('WP0 labels changed')
    labels = np.load(wp0 / 'weak_labels.npz')
    probs = np.load(result_dir / 'inner_val_probs.npz')
    comps = list(zip(protocol['inner_component_ids'], protocol['bundle']['inner_components']))
    dropped = {a: int(np.isin(labels[a][:, -1], (0, 1)).sum()) for a in protocol['bundle']['inner']}

    features = sorted({k.split('/')[0] for k in probs.files})
    table = {}
    for f in features:
        rows, mean_ap = component_ap({a: probs[f'{f}/{a}'] for a in protocol['bundle']['inner']}, labels, comps)
        table[f] = {'mean_ap': mean_ap, 'components': rows}

    def diag_ok(arm):
        rec = res['arms'].get(arm)
        if not rec or rec['status'] != 'complete':
            return False, 'not complete'
        d = rec['diagnostics'][-1]
        why = [k for k, ok in (('finite', d['finite']), ('no collapse', not d['collapse']),
                               ('leak', d['leak']['pass']), ('controls', d['beats_controls'])) if not ok]
        return not why, why or 'pass'

    screen = {}
    simple = [table[s]['mean_ap'] for s in G1['simple_probes'] if s in table]
    for arm in G1['latent_arms']:
        ok, why = diag_ok(arm)
        ap = table.get(arm, {}).get('mean_ap')
        beats = ap is not None and all(s is not None and ap > s for s in simple) and len(simple) == 2
        paired = None
        if arm in table and 'pixel' in table:
            paired = [{'component': a['component'], 'difference': None if a['ap'] is None or b['ap'] is None
                       else a['ap'] - b['ap']} for a, b in zip(table[arm]['components'], table['pixel']['components'])]
        screen[arm] = {'diagnostics': why, 'diagnostics_pass': ok, 'mean_ap': ap, 'beats_simple_probes': beats,
                       'viable': ok and beats,
                       'mean_ap_minus_pixel': None if ap is None or table.get('pixel', {}).get('mean_ap') is None
                       else ap - table['pixel']['mean_ap'], 'paired_by_component': paired}
    out = {'created_utc': now(), 'source_sha256': sha(__file__), 'result_dir': str(result_dir),
           'protocol_sha256': res['protocol_sha256'], 'dropped_last_column_labelled_cells': dropped,
           'ap': table, 'pixel_diagnostics': diag_ok('pixel')[1], 'g1': screen,
           'g1_pass': any(s['viable'] for s in screen.values())}
    save(result_dir / 'score.json', out)
    for f in features:
        print(f'{f:13s} mean AP {table[f]["mean_ap"]:.4f}  ' +
              '  '.join(f'c{r["component"]}:{r["ap"]:.4f}' for r in table[f]['components'] if r['ap'] is not None))
    for arm, s in screen.items():
        print(arm, {k: v for k, v in s.items() if k != 'paired_by_component'})
    print('G1 pass', out['g1_pass'])


def seeds(stage_dir, result_dirs):
    protocol = load(stage_dir / 'protocol.json')
    rule = protocol['seed_rule']
    rows = []
    for d in result_dirs:
        s, r = load(d / 'score.json'), load(d / 'result.json')
        if r['protocol_sha256'] != sha(stage_dir / 'protocol.json'):
            raise SystemExit(f'{d} was produced under a different protocol')
        ap = {f: v['mean_ap'] for f, v in s['ap'].items()}
        comp = {f: {c['component']: c['ap'] for c in v['components']} for f, v in s['ap'].items()}
        rows.append({'seed': r['seed'], 'dir': str(d), 'ap': ap, 'component_ap': comp,
                     'diagnostics': {a: s['g1'][a]['diagnostics'] for a in s['g1']} | {'pixel': s['pixel_diagnostics']},
                     'dense_viable': s['g1']['dense']['viable'],
                     'rank_500': {a: v['diagnostics'][-1]['effective_rank'] for a, v in r['arms'].items()}})
    if sorted(x['seed'] for x in rows) != sorted(rule['seeds']):
        raise SystemExit('Seed set differs from the rule')
    # An arm stopped by the frozen collapse rule has no features or AP in that seed: report it, never impute.
    feats = sorted({f for x in rows for f in x['ap']})
    have = {f: [x for x in rows if x['ap'].get(f) is not None] for f in feats}
    summary = {f: {'n_seeds': len(have[f]), 'seeds': [x['seed'] for x in have[f]],
                   'mean': float(np.mean([x['ap'][f] for x in have[f]])) if have[f] else None,
                   'sd': float(np.std([x['ap'][f] for x in have[f]], ddof=1)) if len(have[f]) > 1 else None}
               for f in feats}
    pairs = {'dense-raw': ('dense', 'raw_contrast'), 'dense-random': ('dense', 'random'), 'dense-pixel': ('dense', 'pixel'),
             'jepa-pixel': ('jepa', 'pixel'), 'dense-jepa': ('dense', 'jepa'), 'jepa-raw': ('jepa', 'raw_contrast'),
             'jepa-random': ('jepa', 'random')}
    paired = {k: {x['seed']: x['ap'][a] - x['ap'][b] for x in rows
                  if x['ap'].get(a) is not None and x['ap'].get(b) is not None} for k, (a, b) in pairs.items()}
    margin = [x['ap']['dense'] - max(x['ap']['raw_contrast'], x['ap']['random'])
              if x['ap'].get('dense') is not None else None for x in rows]
    wins = sum(x['dense_viable'] for x in rows)
    comps = sorted(rows[0]['component_ap']['raw_contrast'], key=int)
    by_comp = {f: {c: float(np.mean([x['component_ap'][f][c] for x in have[f]])) for c in comps}
               for f in feats if have[f]}
    stopped = {x['seed']: {a: d for a, d in x['diagnostics'].items() if d != 'pass'} for x in rows}
    out = {'created_utc': now(), 'source_sha256': sha(__file__), 'rule': rule, 'per_seed': rows,
           'summary': summary, 'not_passing_by_seed': stopped,
           'paired': {k: {'by_seed': v, 'n': len(v), 'mean': float(np.mean(list(v.values()))) if v else None,
                          'positive': int(sum(d > 0 for d in v.values()))} for k, v in paired.items()},
           'dense_margin_over_better_simple': margin, 'dense_viable_seeds': wins,
           'component_mean_ap': by_comp,
           'holds': wins >= 4 and None not in margin and float(np.mean(margin)) > 0}
    save(stage_dir.parent / 'seed_summary.json', out)
    for x in sorted(rows, key=lambda x: x['seed']):
        print(x['seed'], '  '.join(f'{f}:{x["ap"][f]:.4f}' if x['ap'].get(f) is not None else f'{f}:stopped'
                                   for f in feats), 'dense viable', x['dense_viable'],
              'rank', {a: round(v, 1) for a, v in x['rank_500'].items()})
    for f in feats:
        s = summary[f]
        print(f'{f:13s} n={s["n_seeds"]} mean {s["mean"]:.4f} sd {s["sd"] if s["sd"] is None else round(s["sd"], 4)}')
    for k, v in out['paired'].items():
        print(k, None if v['mean'] is None else round(v['mean'], 4), f'{v["positive"]}/{v["n"]} positive')
    print('dense margin over better simple probe', np.round(margin, 4), 'viable seeds', wins, 'HOLDS', out['holds'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage')
    s.add_argument('--wp0', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--seeds', type=int, nargs='*', default=None)
    s = sub.add_parser('seeds')
    s.add_argument('--stage', type=Path, required=True)
    s.add_argument('--results', type=Path, nargs='+', required=True)
    s = sub.add_parser('score')
    s.add_argument('--stage', type=Path, required=True)
    s.add_argument('--result', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'stage':
        if args.seeds is not None and sorted(args.seeds) != sorted(SEED_RULE['seeds']):
            raise SystemExit('Seeds differ from SEED_RULE')
        stage(args.wp0, args.out, args.seeds)
    elif args.cmd == 'seeds':
        seeds(args.stage, args.results)
    else:
        score(args.stage, args.result)


if __name__ == '__main__':
    main()
