"""Refit the operational P_v4 baseline inside the WP0 partitions.

See tasks/PV4-Refit.md and the research plan 03_Disciplines/JEPA_Power_Line_Detection_Plan.md#full-development-comparison.

Commands (run from the repository root)
  check  --out DIR   refit the archived recipe on the old five folds and compare with runs/linear-v4/oof/P_v4.npz
  refit  --out DIR   fit on WP0 training areas only; maps for inner validation, grouped out-of-fold maps for
                     training, and sealed outer maps (hashed, not scored)

The recipe is linear_v4's: v3 Track B multi-year features plus v4 strip features, the v3 power target (OSM power
>= 35 kV or unknown voltage, 15 m positive, 100 m ignore; Pärnu manual axis in its own area's labels), all
positives and up to 12,000 negatives per area (seed 0), and the same HistGradientBoosting settings. Only the
training areas change.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from subgrid import linear_v4 as v4
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.jepa_wp1 import WP0_LABELS_SHA256, WP0_MANIFEST_SHA256, component_ap

ROOT = Path(__file__).resolve().parent.parent
COHORT = ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'
ARCHIVE = ROOT / 'runs' / 'linear-v4' / 'oof' / 'P_v4.npz'
WP0 = ROOT / 'runs' / 'jepa-wp0-20261225'

RULES = {
    'recipe': 'linear_v4 P_v4: all v3+v4 feature columns, target yP, max_pos None, max_neg 12000, sample seed 0, '
              'hgb(seed 0)',
    'train_oof_folds': 4,
    'train_oof_grouping': 'whole WP0 components; seeded order (20261226), each to the fold with fewest areas',
    'train_oof_seed': 20261226,
    'outer': 'maps written to a separate sealed file and hashed; no score is computed or printed',
    'scores': 'inner validation only: AP against WP0 weak high-voltage labels by component (the WP1 G1 measure) '
              'and pooled AP against the v3 power target',
}


def items():
    return v4.load_items(COHORT)


def cols(its):
    return list(range(len(its[0]['n3']) + len(its[0]['n4'])))


def fit(its, idx):
    X, y = v4.sample_xy(its, idx, cols(its), 'yP', max_pos=None)
    return v4.hgb().fit(X, y), len(y)


def predict(clf, it, c):
    h, w = it['shape']
    p = clf.predict_proba(it['X'].reshape(h * w, -1)[:, c])[:, 1].reshape(h, w).astype('float32')
    p[~it['valid']] = np.nan
    return p


def check(out):
    """Reproduce the archived out-of-fold P_v4 maps with the old folds."""
    its = items()
    c = cols(its)
    arch = np.load(ARCHIVE)
    rows = {}
    for k in sorted({it['fold'] for it in its}):
        clf, n = fit(its, [i for i, it in enumerate(its) if it['fold'] != k])
        for it in its:
            if it['fold'] == k:
                p = predict(clf, it, c)
                a = arch[it['aid']]
                rows[it['aid']] = {'fold': k, 'max_abs_diff': float(np.nanmax(np.abs(p - a))),
                                   'nan_match': bool(np.array_equal(np.isnan(p), np.isnan(a)))}
        print(f'fold {k}: {n} samples', flush=True)
    worst = max(r['max_abs_diff'] for r in rows.values())
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'check.json', {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
                              'archive_sha256': sha(ARCHIVE), 'areas': rows, 'max_abs_diff': worst})
    print('max abs difference from archive', worst, 'NaN masks match', all(r['nan_match'] for r in rows.values()))


def grouped_folds(train, comps):
    """Whole training components into K folds, balanced by area count."""
    order = [c for c in comps if any(a in train for a in c)]
    random.Random(RULES['train_oof_seed']).shuffle(order)
    order.sort(key=lambda c: -sum(a in train for a in c))
    load_, fold = Counter(), {}
    for c in order:
        k = min(range(RULES['train_oof_folds']), key=lambda j: (load_[j], j))
        for a in c:
            if a in train:
                fold[a] = k
        load_[k] += sum(a in train for a in c)
    return fold


def refit(out):
    if sha(WP0 / 'split_manifest.json') != WP0_MANIFEST_SHA256 or sha(WP0 / 'weak_labels.npz') != WP0_LABELS_SHA256:
        raise SystemExit('WP0 outputs differ from the frozen manifest')
    m = load(WP0 / 'split_manifest.json')
    part = m['partition_of_area']
    its = items()
    if sorted(it['aid'] for it in its) != sorted(part):
        raise SystemExit('Cohort areas differ from the WP0 partition')
    c = cols(its)
    pos = {it['aid']: i for i, it in enumerate(its)}
    train = sorted(a for a, p in part.items() if p == 'train')
    inner = sorted(a for a, p in part.items() if p == 'inner_val')
    outer = sorted(a for a, p in part.items() if p == 'outer')
    cache_sha = {a: sha(v4.CACHE / f'{a}.npz') for a in sorted(part)}

    clf, n = fit(its, [pos[a] for a in train])
    print(f'full training fit: {n} samples', flush=True)
    inner_maps = {a: predict(clf, its[pos[a]], c) for a in inner}
    outer_maps = {a: predict(clf, its[pos[a]], c) for a in outer}

    comps = [[a for a in comp['areas'] if a in part] for comp in m['components'] if comp.get('partition') == 'train']
    fold = grouped_folds(set(train), comps)
    oof = {}
    for k in range(RULES['train_oof_folds']):
        held = [a for a in train if fold[a] == k]
        f_clf, f_n = fit(its, [pos[a] for a in train if fold[a] != k])
        for a in held:
            oof[a] = predict(f_clf, its[pos[a]], c)
        print(f'train fold {k}: held {held}, {f_n} samples', flush=True)

    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'P_v4_inner_val.npz', **inner_maps)
    np.savez_compressed(out / 'P_v4_train_oof.npz', **oof)
    np.savez_compressed(out / 'P_v4_outer_SEALED.npz', **outer_maps)

    # Scores on inner validation only.
    labels = np.load(WP0 / 'weak_labels.npz')
    inner_comps = [(comp['component'], [a for a in comp['areas'] if a in inner])
                   for comp in m['components'] if comp.get('partition') == 'inner_val']
    trimmed = {a: inner_maps[a][:, :-1] for a in inner}          # same trimmed grid as the WP1 screen
    rows, mean_ap = component_ap({a: np.nan_to_num(v) for a, v in trimmed.items()}, labels, inner_comps)
    arch = np.load(ARCHIVE)
    rows_arch, mean_arch = component_ap({a: np.nan_to_num(arch[a][:, :-1]) for a in inner}, labels, inner_comps)
    yp = np.concatenate([its[pos[a]]['yP'][its[pos[a]]['yP'] >= 0] for a in inner])
    pp = np.concatenate([np.nan_to_num(inner_maps[a])[its[pos[a]]['yP'] >= 0] for a in inner])
    pa = np.concatenate([np.nan_to_num(arch[a])[its[pos[a]]['yP'] >= 0] for a in inner])
    result = {
        'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__), 'rules': RULES,
        'wp0_manifest_sha256': WP0_MANIFEST_SHA256, 'cohort_sha256': sha(COHORT), 'cache_sha256': cache_sha,
        'partitions': {'train': train, 'inner_val': inner, 'outer': outer},
        'train_samples': n, 'train_oof_fold': fold,
        'files_sha256': {f: sha(out / f) for f in ('P_v4_inner_val.npz', 'P_v4_train_oof.npz',
                                                   'P_v4_outer_SEALED.npz')},
        'inner_val': {
            'refit_hv_ap_by_component': rows, 'refit_hv_mean_ap': mean_ap,
            'archived_oof_hv_ap_by_component': rows_arch, 'archived_oof_hv_mean_ap': mean_arch,
            'refit_v3_target_pooled_ap': float(average_precision_score(yp == 1, pp)),
            'archived_oof_v3_target_pooled_ap': float(average_precision_score(yp == 1, pa)),
            'note': 'Archived maps came from the old five folds, under which component 5 was split across folds; '
                    'their inner-validation scores are shown only to measure that leak.'},
    }
    save(out / 'refit.json', result)
    print('inner hv mean AP: refit', round(mean_ap, 4), 'archived old-fold OOF', round(mean_arch, 4))
    for r, ra in zip(rows, rows_arch):
        print(' component', r['component'], r['areas'], 'refit', round(r['ap'], 4), 'archived', round(ra['ap'], 4))
    print('inner v3-target pooled AP: refit', round(result['inner_val']['refit_v3_target_pooled_ap'], 4),
          'archived', round(result['inner_val']['archived_oof_v3_target_pooled_ap'], 4))
    print('outer maps sealed:', result['files_sha256']['P_v4_outer_SEALED.npz'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('check', 'refit'):
        sub.add_parser(name).add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    {'check': check, 'refit': refit}[args.cmd](args.out)


if __name__ == '__main__':
    main()
