"""Track B, priority 1: score scale against rank and contrast on grouped training folds (A0 against D2).

Design: 04_Problems_and_Cases/JEPA_Ridge_Diagnostic_Stage_0.md#next-checks-under-a-separate-protocol in the research
vault. Record: tasks/Ridge-Response.md.

Commands (run from the repository root, each into a new directory)
  fit     --out DIR             D2 (P_v4 + 20 raw-band and contrast channels) on the four grouped training folds,
                                normalisation refitted inside each fold; A0 refitted on the same cells as a check
  measure --fit DIR --out DIR   peak, within-map percentile, centre-to-flank contrast and matched background
                                discrimination at the 185 eligible training spans, for A0 and D2

Only the 16 WP0 training areas supply imagery, feature caches, labels and predictions. The shared manifests
describe all partitions. No ridge extraction, linking or coverage computation belongs to this check.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString
from sklearn.metrics import roc_auc_score

from subgrid import jepa_compare as jc
from subgrid import pv4_refit
from subgrid import linear_v4 as v4
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.jepa_wp0 import REGISTRY
from subgrid.jepa_wp1 import WP0_MANIFEST_SHA256, reflectance

ROOT = Path(__file__).resolve().parent.parent
WP0 = ROOT / 'runs' / 'jepa-wp0-20261225'
REFIT = ROOT / 'runs' / 'pv4-refit-20261225' / 'refit'
REFIT_SHA256 = 'a47633395ae57b7ef93236b45e0698e13cd272450c8d480beb1b9223273003f9'

RULES = {
    'partition': 'WP0 training areas only (16), grouped folds from runs/pv4-refit-20261225/refit/refit.json',
    'd2': 'P_v4 218 columns + the 20 WP1 channels (4 standardised 2025 bands, 16 directional contrasts); '
          'per fold, mean and std fitted on that fold\'s training areas\' valid cells, invalid filled with 0, '
          'contrasts on the even-trimmed grid (jepa_compare.contrast_cells)',
    'sampling': 'jepa_compare.sample_points: all yP positives and up to 12,000 negatives per area, seed 0, the '
                'fold\'s training areas in sorted order (identical to the A0 refit, checked)',
    'model': 'linear_v4.hgb(seed 0)',
    'positions': 'both supports and the midpoint of each WP0 eligible span',
    'peak': 'maximum probability over valid cells whose centre is within 40 m of the position',
    'percentile': '100 x share of the area-map\'s valid cells with probability <= the value',
    'span_values': 'minimum over the three positions (the weakest position limits a ridge)',
    'contrast': 'median over valid cells within 15 m of the support-to-support axis minus median over valid '
                'cells 60-100 m from it whose projection falls within the axis; on probabilities and on '
                'within-map percentiles',
    'background': 'the axis translated 300 m along each normal; kept if all three positions lie on valid cells '
                  'and every point of the translated axis is > 100 m from any mapped OSM power way',
    'discrimination': 'AUC of span minimum peak (and percentile), spans against kept backgrounds, '
                      'pooled over training areas and by component',
    'strata': 'all spans; component 1; all without component 1; each other component with spans',
    'reading': 'descriptive. A falling score scale with stable or rising percentiles, rank contrast and '
               'percentile AUC would be the pattern that motivates a calibration study; it must hold without '
               'component 1 to count. No threshold, filter or linker is changed or chosen here.',
}


def check_inputs():
    if sha(WP0 / 'split_manifest.json') != WP0_MANIFEST_SHA256 or sha(REFIT / 'refit.json') != REFIT_SHA256:
        raise SystemExit('WP0 or the grouped refit record changed')
    m = load(WP0 / 'split_manifest.json')
    refit = load(REFIT / 'refit.json')
    if sha(REGISTRY) != m['registry_sha256'] or refit['wp0_manifest_sha256'] != WP0_MANIFEST_SHA256:
        raise SystemExit('Area registry or refit differs from WP0')
    if sha(REFIT / 'P_v4_train_oof.npz') != refit['files_sha256']['P_v4_train_oof.npz']:
        raise SystemExit('A0 training out-of-fold maps changed')
    train = sorted(a for a, p in m['partition_of_area'].items() if p == 'train')
    if sorted(refit['train_oof_fold']) != train:
        raise SystemExit('Fold assignment does not cover the training areas')
    by_id = {a['aoi_id']: a for a in load(REGISTRY)['aois'] if a['aoi_id'] in train}
    for aid in train:
        d = Path(by_id[aid]['dir'])
        for n, h in m['areas'][aid]['inputs_sha256'].items():
            if sha(d / n) != h:
                raise SystemExit(f'Input changed since WP0: {aid}/{n}')
    return m, refit, train, by_id


def training_items(train, refit):
    """Read just the P_v4 arrays needed by the fit, in the refit's sorted training order."""
    items = []
    for aid in train:
        path = v4.CACHE / f'{aid}.npz'
        if sha(path) != refit['cache_sha256'][aid]:
            raise SystemExit(f'P_v4 feature cache differs from refit: {aid}')
        with np.load(path) as z:
            valid = z['valid']
            items.append(dict(aid=aid, valid=valid, shape=valid.shape, yP=z['yP'], n3=z['n3'], n4=z['n4'],
                              X=np.concatenate([z['X3'], z['X4']], axis=-1)))
    return items


# ---------- fit ----------

def fold_bundle(by_id, train_areas, fit_areas):
    refl = {a: reflectance(by_id[a])[:2] for a in train_areas}
    stack = np.concatenate([refl[a][0][:, refl[a][1]] for a in fit_areas], axis=1)
    mean, std = stack.mean(1), stack.std(1)
    x = {a: np.nan_to_num((refl[a][0] - mean[:, None, None]) / std[:, None, None], nan=0.0).astype(np.float32)
         for a in train_areas}
    return x, mean.tolist(), std.tolist()


def fit(out):
    _, refit, train, by_id = check_inputs()
    fold = refit['train_oof_fold']
    its = training_items(train, refit)
    pos = {it['aid']: i for i, it in enumerate(its)}
    base = pv4_refit.cols(its)
    a0 = np.load(REFIT / 'P_v4_train_oof.npz')
    out.mkdir(parents=True, exist_ok=False)
    maps, record = {}, {'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__),
                        'compare_sha256': sha(jc.__file__), 'rules': RULES, 'folds': {},
                        'wp0_manifest_sha256': WP0_MANIFEST_SHA256, 'refit_sha256': sha(REFIT / 'refit.json')}
    for k in sorted(set(fold.values())):
        held = [a for a in train if fold[a] == k]
        fit_areas = [a for a in train if fold[a] != k]
        idx = [pos[a] for a in fit_areas]
        pts = jc.sample_points(its, idx)
        y = np.concatenate([its[i]['yP'][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])
        Xb = np.vstack([its[i]['X'][p[:, 0], p[:, 1]][:, base] for i, p in zip(idx, pts)])
        # Check: A0 on the same cells must reproduce the saved grouped maps exactly.
        clf0 = v4.hgb().fit(Xb, y)
        worst = 0.0
        for a in held:
            p0 = pv4_refit.predict(clf0, its[pos[a]], base)
            if not np.array_equal(np.isnan(p0), np.isnan(a0[a])):
                raise SystemExit(f'A0 refit NaN mask differs: {a}')
            worst = max(worst, float(np.nanmax(np.abs(p0 - a0[a]))))
        if worst != 0.0:
            raise SystemExit(f'A0 refit differs from the saved grouped maps in fold {k}: {worst}')
        del clf0
        x, mean, std = fold_bundle(by_id, train, fit_areas)
        ex = {a: jc.contrast_cells(x[a], its[pos[a]]['shape']) for a in train}
        X = np.hstack([Xb, np.vstack([ex[its[i]['aid']][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])])
        clf = v4.hgb().fit(X, y)
        for a in held:
            it = its[pos[a]]
            h, w = it['shape']
            Xa = np.concatenate([it['X'][..., base], ex[a]], axis=-1).reshape(h * w, -1)
            p = clf.predict_proba(Xa)[:, 1].reshape(h, w).astype('float32')
            p[~it['valid']] = np.nan
            maps[a] = p
        record['folds'][str(k)] = {'held_out': held, 'samples': int(len(y)), 'columns': int(X.shape[1]),
                                   'n_iter': int(clf.n_iter_), 'normalisation': {'mean': mean, 'std': std},
                                   'a0_check_max_abs_diff': worst}
        print(f'fold {k}: held {held}, {len(y)} samples, {X.shape[1]} columns, A0 check {worst}', flush=True)
        del ex, X, clf
    np.savez_compressed(out / 'D2_train_oof.npz', **maps)
    record['files_sha256'] = {'D2_train_oof.npz': sha(out / 'D2_train_oof.npz')}
    save(out / 'fit.json', record)


# ---------- measure ----------

def cell_centres(shape, t):
    h, w = shape
    rr, cc = np.mgrid[0:h, 0:w]
    return np.column_stack([t[2] + (cc.ravel() + .5) * t[0], t[5] + (rr.ravel() + .5) * t[4]])


def percentile_map(p):
    v = p[np.isfinite(p)]
    s = np.sort(v)
    out = np.full(p.shape, np.nan, np.float64)
    ok = np.isfinite(p)
    out[ok] = 100.0 * np.searchsorted(s, p[ok], side='right') / len(s)
    return out, s


def pct_of(value, s):
    if not len(s) or not np.isfinite(value).all():
        raise ValueError('A percentile requires a finite score at every position and a non-empty reference')
    return 100.0 * np.searchsorted(s, value, side='right') / len(s)


def position_peaks(p, xy, pts, tol=40.0):
    """Maximum over finite cells within tol of each point; NaN if none."""
    ok = np.isfinite(p.ravel())
    vals = p.ravel()[ok]
    c = xy[ok]
    out = []
    for q in pts:
        d2 = ((c - q) ** 2).sum(1)
        sel = d2 <= tol * tol
        out.append(float(vals[sel].max()) if sel.any() else np.nan)
    return np.array(out)


def axis_contrast(p, xy, a, b, centre=15.0, flank=(60.0, 100.0)):
    a, b = np.asarray(a), np.asarray(b)
    u = (b - a) / np.linalg.norm(b - a)
    rel = xy - a
    along = rel @ u
    across = np.abs(rel @ np.array([-u[1], u[0]]))
    L = np.linalg.norm(b - a)
    inside = (along >= 0) & (along <= L)
    v = p.ravel()
    fin = np.isfinite(v)
    c = inside & (across <= centre) & fin
    f = inside & (across >= flank[0]) & (across <= flank[1]) & fin
    if not c.any() or not f.any():
        return np.nan
    return float(np.median(v[c]) - np.median(v[f]))


def backgrounds(span, valid_fn, power, offset=300.0, clearance=100.0):
    a, b = np.asarray(span['a']), np.asarray(span['b'])
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    out = []
    for sgn in (1, -1):
        aa, bb = a + sgn * offset * n, b + sgn * offset * n
        pts = np.array([aa, (aa + bb) / 2, bb])
        if not all(valid_fn(q) for q in pts):
            continue
        if power is not None and shapely.distance(LineString([aa, bb]), power) <= clearance:
            continue
        out.append(pts)
    return out


def measure(fitdir, out):
    m, refit, train, by_id = check_inputs()
    rec = load(fitdir / 'fit.json')
    if rec['wp0_manifest_sha256'] != WP0_MANIFEST_SHA256 or rec['refit_sha256'] != REFIT_SHA256:
        raise SystemExit('D2 fit uses different partitions')
    folds = refit['train_oof_fold']
    if set(rec['folds']) != {str(k) for k in folds.values()}:
        raise SystemExit('D2 fold set differs from A0')
    for k, fold in rec['folds'].items():
        if fold['held_out'] != [a for a in train if str(folds[a]) == k] or fold['a0_check_max_abs_diff'] != 0:
            raise SystemExit(f'D2 held-out areas or A0 reproduction mismatch: fold {k}')
    if sha(fitdir / 'D2_train_oof.npz') != rec['files_sha256']['D2_train_oof.npz']:
        raise SystemExit('D2 maps changed')
    comp = {a: c['component'] for c in m['components'] for a in c['areas'] if a in train}
    maps = {'A0': np.load(REFIT / 'P_v4_train_oof.npz'), 'D2': np.load(fitdir / 'D2_train_oof.npz')}
    if any(sorted(z.files) != train for z in maps.values()):
        raise SystemExit('Expected exactly the WP0 training maps')
    rows, bg_rows = [], []
    for aid in train:
        spans = m['areas'][aid]['spans']
        if not spans:
            continue
        a = by_id[aid]
        t = a['transform']
        shape = tuple(a['shape'])
        xy = cell_centres(shape, t)
        power, _ = jc.osm_lines(a)
        valid = maps['A0'][aid]

        def valid_fn(q):
            r, c, ok = v4.xy_to_rc(np.array([q]), t, shape)
            return bool(ok[0]) and np.isfinite(valid[r[0], c[0]])

        bgs = [backgrounds(s, valid_fn, power) for s in spans]
        for name, arr in maps.items():
            p = arr[aid].astype(np.float64)
            if p.shape != shape or not np.array_equal(np.isfinite(p), np.isfinite(valid)):
                raise SystemExit(f'Map shape or finite mask mismatch: {aid}')
            pm, s_sorted = percentile_map(p)
            for i, s in enumerate(spans):
                pts = np.array([s['a'], (np.asarray(s['a']) + np.asarray(s['b'])) / 2, s['b']])
                pk = position_peaks(p, xy, pts)
                pc = pct_of(pk, s_sorted)
                rows.append({'map': name, 'area': aid, 'component': comp[aid], 'span': i,
                             'stratum': s['stratum'], 'length_m': s['m'],
                             'peak_a': pk[0], 'peak_mid': pk[1], 'peak_b': pk[2], 'peak_min': float(np.nanmin(pk)),
                             'pct_min': float(np.nanmin(pc)),
                             'ge_0.4': int(np.nanmin(pk) >= 0.4), 'ge_0.6': int(np.nanmin(pk) >= 0.6),
                             'contrast_p': axis_contrast(p, xy, s['a'], s['b']),
                             'contrast_pct': axis_contrast(pm, xy, s['a'], s['b'])})
                for j, bp in enumerate(bgs[i]):
                    bk = position_peaks(p, xy, bp)
                    bg_rows.append({'map': name, 'area': aid, 'component': comp[aid], 'span': i, 'side': j,
                                    'peak_min': float(np.nanmin(bk)), 'pct_min': float(np.nanmin(pct_of(bk, s_sorted)))})
        print(aid, len(spans), 'spans', sum(len(b) for b in bgs), 'backgrounds', flush=True)

    comps_with = sorted({r['component'] for r in rows})
    strata = {'all': lambda r: True, 'component_1': lambda r: r['component'] == 1,
              'without_component_1': lambda r: r['component'] != 1}
    for c in comps_with:
        if c != 1:
            strata[f'component_{c}'] = (lambda c: lambda r: r['component'] == c)(c)
    summary = {}
    for sname, f in strata.items():
        res = {}
        for name in maps:
            sr = [r for r in rows if r['map'] == name and f(r)]
            br = [r for r in bg_rows if r['map'] == name and f(r)]
            if not sr:
                continue
            g = {k: float(np.nanmean([r[k] for r in sr])) for k in
                 ('peak_min', 'pct_min', 'ge_0.4', 'ge_0.6', 'contrast_p', 'contrast_pct')}
            g['spans'] = len(sr)
            g['backgrounds'] = len(br)
            for key in ('peak_min', 'pct_min'):
                y = [1] * len(sr) + [0] * len(br)
                v = [r[key] for r in sr] + [r[key] for r in br]
                g[f'auc_{key}'] = float(roc_auc_score(y, v)) if br else None
            res[name] = g
        if 'A0' in res and 'D2' in res:
            a0 = [r for r in rows if r['map'] == 'A0' and f(r)]
            d2 = [r for r in rows if r['map'] == 'D2' and f(r)]
            res['paired'] = {
                'd2_minus_a0': {k: res['D2'][k] - res['A0'][k] for k in res['A0']
                                if isinstance(res['A0'][k], float) and res['D2'][k] is not None},
                'spans_peak_down_pct_not_down': int(sum(d['peak_min'] < x['peak_min'] and d['pct_min'] >= x['pct_min']
                                                       for x, d in zip(a0, d2))),
                'spans_peak_down': int(sum(d['peak_min'] < x['peak_min'] for x, d in zip(a0, d2))),
                'spans_pct_down': int(sum(d['pct_min'] < x['pct_min'] for x, d in zip(a0, d2))),
            }
        summary[sname] = res
    out.mkdir(parents=True, exist_ok=False)
    for fname, data in (('spans.csv', rows), ('backgrounds.csv', bg_rows)):
        with (out / fname).open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    save(out / 'summary.json', {
        'created_utc': now(), 'source_commit': commit(), 'source_sha256': sha(__file__), 'rules': RULES,
        'inputs_sha256': {'A0': sha(REFIT / 'P_v4_train_oof.npz'), 'D2': sha(fitdir / 'D2_train_oof.npz'),
                          'fit.json': sha(fitdir / 'fit.json'), 'wp0_manifest': WP0_MANIFEST_SHA256},
        'outputs_sha256': {f: sha(out / f) for f in ('spans.csv', 'backgrounds.csv')},
        'summary': summary})
    for sname, res in summary.items():
        print(sname, {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
                      for k, v in res.items() if k != 'paired'})
        if 'paired' in res:
            print('  paired', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res['paired'].items()
                               if k != 'd2_minus_a0'},
                  {k: round(v, 3) for k, v in res['paired']['d2_minus_a0'].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('fit').add_argument('--out', type=Path, required=True)
    mm = sub.add_parser('measure')
    mm.add_argument('--fit', type=Path, required=True)
    mm.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'fit':
        fit(args.out)
    else:
        measure(args.fit, args.out)


if __name__ == '__main__':
    main()
