"""Stage 2 development screen: simple within-season temporal features added to P_v4.

Design: 04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md#stage-2-simple-temporal-features-in-p_v4 and
"Decisions after review" in the research vault. Record: tasks/Temporal-Stage2.md.

Commands (run from the repository root, each into a new directory unless stated)
  freeze   --out STAGE                          check every input hash; write protocol.json with code hashes, rules,
                                                jobs, training systems and the released counts to reproduce
  features --stage STAGE --out FEAT             D2-window, T1, T2 and T1-cloudy inputs for the 16 training and
                                                8 inner areas (unstandardised), four-day rule, registration shares
  fit      --stage STAGE --features FEAT --out FITS
                                                four grouped folds plus the final fit on all 16 training areas;
                                                normalisation per arm and per fit on that fit's areas only.
                                                May be resumed into the same FITS directory
  score    --stage STAGE --features FEAT --fits FITS --out SCORE
                                                refuses until every map exists and matches its hash; reproduces the
                                                released A0 and D2 counts first or stops; runs once

No outer-area features, labels or maps are loaded. The outer archives are only hashed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

from subgrid import (corridor_data, corridor_ml, corridor_ml_v3, jepa_compare_worker, jepa_wp0, jepa_wp1,
                     linear_v4_data, linear_v5, linked_corridors)
from subgrid import jepa_compare as jc
from subgrid import jepa_stage0 as s0
from subgrid import jepa_wp1_worker as wp1
from subgrid import linear_v4 as v4
from subgrid import moss_las_eval as las
from subgrid import pv4_refit
from subgrid import ridge_response as rr
from subgrid import temporal_gate as gate
from subgrid import temporal_stage1 as ts1
from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.jepa_wp1 import WP0_LABELS_SHA256, WP0_MANIFEST_SHA256, component_ap

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'runs'
MASKS = RUNS / 'temporal-stage1-20261226' / 'masks'
BANDS = RUNS / 'temporal-stage1-20261226' / 'bands'
COMPARE = RUNS / 'jepa-compare-20261225'
RESPONSE = RUNS / 'ridge-response-20261226' / 'fit'
BUDGET_CHECK = RUNS / 'budget-oof-20261225' / 'train_oof_shortlist_check.txt'

PINNED = {
    'runs/jepa-wp0-20261225/split_manifest.json': WP0_MANIFEST_SHA256,
    'runs/jepa-wp0-20261225/weak_labels.npz': WP0_LABELS_SHA256,
    'runs/pv4-refit-20261225/refit/refit.json': rr.REFIT_SHA256,
    'runs/pv4-refit-20261225/refit/P_v4_train_oof.npz':
        '08a7a7941e9db6535d79ea9739ea33c6436db1dec83ad18dee06aff15613edf7',
    'runs/pv4-refit-20261225/refit/P_v4_inner_val.npz':
        '482b8a2311bc644281fd9d4b888e4b2f82f58656a378749f24ce3e32f29fe207',
    'runs/ridge-response-20261226/fit/D2_train_oof.npz':
        'dced3ff2f3639f538acf6c290145a14a9afc182789101ce7b7f61bc8b76ee491',
    'runs/ridge-response-20261226/fit/fit.json': 'fc78c5daf42f0d8d95550007badb63404b5d684afd1be5f00ba978980560719d',
    'runs/jepa-compare-20261225/fits/D2_inner_val.npz':
        '8d5a1986e14fbe7dfe7917b518164f5cd4fe58d2b9c9741d85ab5470eaa808dd',
    'runs/jepa-compare-20261225/fits/fits.json': 'db455a3d1a1b11bd1f14b94bb85be0f708b8747d62bb929bb9c983d23fe3341a',
    'runs/jepa-compare-20261225/stage/protocol.json':
        '47dac7096d54ca23ff88091f41abd6faa9c4fd61d19cf482264e37c90e373bd7',
    'runs/jepa-compare-20261225/stage/amendment_1.json':
        'bc29defbe06b1a963376d80b6a9af1cc171042568612d652e5ca190a1fe65d9f',
    'runs/jepa-compare-20261225/score_inner/score_inner_val.json':
        '9552d9c2f23b3671835a3ab288777b1c50bb005c50fa0115aad82332f67d3450',
    'runs/budget-oof-20261225/budget.json': 'd8f8e6b78dcfde9a1ea058f4d7999338feb199e618584323d5542b0f0f34ce8a',
    'runs/budget-oof-20261225/train_oof_shortlist_check.txt':
        'f9256a20c475b02b920454c222a907ef3f84e2b3b8928ada989ca530777109c1',
    'runs/temporal-stage1-20261226/masks/manifest.json':
        '640182a2ad402f21c07fd6a1bd0f9de60cf7593a59e24af7c28d405997fafbbe',
    'runs/temporal-stage1-20261226/masks/report.json':
        'bbdac43dba24c16154f38f4e091794f4a7499156f2fd48c28b3b4ebc9e85297b',
    'runs/temporal-stage1-20261226/bands/bands.json':
        'ea21b7faef9e2a8c06f475fd2c170fc4bf67fe1eefc4960af68733152445406b',
    'runs/temporal-stage1-20261226/bands/register.json':
        'cad439e5fc7bf1f0141ce5a16a2f7bc55dabb57b1b4513ad2f0696d75865757c',
}
CODE = [sys.modules[__name__], ts1, rr, jc, s0, gate, pv4_refit, v4, linear_v5, linked_corridors, jepa_wp1, wp1,
        jepa_compare_worker, las, corridor_data, jepa_wp0, linear_v4_data, corridor_ml, corridor_ml_v3]

ARMS = {
    'A0': 'P_v4 218 columns only',
    'D2': 'P_v4 + the archived 2025 scene: 4 standardised bands and 16 contrasts (WP1 channels)',
    'D2-window': 'P_v4 + the same 20 channels from the window day with the most band-valid cells, earliest on ties',
    'T1': 'P_v4 + the same 20 channels from the per-cell median of each band over valid days',
    'T2': 'T1 + 4 unscaled bandwise MADs, median and IQR of per-date NDVI, valid-day count (27 added)',
    'T1-cloudy': 'T1 from the archived partly cloudy dates only (descriptive; never enters the gate)',
}
MAIN_ARMS = tuple(ARMS)
SOURCE = {'D2-window': 'window', 'T1': 'median', 'T2': 'median', 'T1-cloudy': 'cloudy'}
KINDS = ('window', 'median', 'cloudy', 'extras')          # inputs to the fits
FEATURE_FILES = KINDS + ('counts',)                         # counts: (2, H, W) valid days, full and partly cloudy
EXTRAS = ('mad_B02', 'mad_B03', 'mad_B04', 'mad_B08', 'ndvi_median', 'ndvi_iqr', 'valid_days')
SERIES_OF = {'T1': 'full', 'T2': 'full', 'T1-cloudy': 'partly_cloudy'}
SPREAD_SEEDS = (1, 2, 3, 4)
SPREAD_ARMS = ('A0', 'D2', 'D2-window', 'T1', 'T2')
JOBS = [(arm, 0) for arm in MAIN_ARMS] + [(arm, s) for s in SPREAD_SEEDS for arm in SPREAD_ARMS]
FOLDS = 4
REUSED = {('A0', 'train'): 'runs/pv4-refit-20261225/refit/P_v4_train_oof.npz',
          ('A0', 'inner_val'): 'runs/pv4-refit-20261225/refit/P_v4_inner_val.npz',
          ('D2', 'train'): 'runs/ridge-response-20261226/fit/D2_train_oof.npz',
          ('D2', 'inner_val'): 'runs/jepa-compare-20261225/fits/D2_inner_val.npz'}
RELEASED = {'train': {'A0': (21, 19)}, 'inner_val': {'A0': (15, 11), 'D2': (14, 14)}}
SEARCH_EXPECTED = {'budget_km_per_km2': 0.5572380834475096, 'sensitivity_budget_km_per_km2': 0.30485102280199244,
                   'tolerance_m': 40.0, 'sensitivity_tolerance_m': 60.0, 'gap_factor': 3}
COUNT_KEYS = ('all', 'primary_stop', 'primary_skip', 'sensitivity_stop', 'sensitivity_skip', 'primary_stop_60m',
              'primary_stop_unbridged')
SUM_KEYS = ('paths', 'candidate_km', 'primary_stop_km', 'primary_stop_allowed_km', 'primary_skip_km',
            'sensitivity_stop_km', 'sensitivity_stop_allowed_km', 'sensitivity_skip_km', 'off_power_km',
            'false_join_proxy')
VERIFIED, UNVERIFIED_LOW = 0.9, 0.2
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
PARTS = ('train', 'inner_val')
MARKER = 'SCORED'
MARKER_NOTE = ('Scoring started {time} under protocol {protocol}. Only the user may remove this marker, with a '
               'dated deviation note in tasks/Temporal-Stage2.md.')

RULES = {
    'partitions': 'the 16 WP0 training areas for four grouped folds (runs/pv4-refit-20261225 refit train_oof_fold) '
                  'and for the final fit on all 16; the final fit is evaluated on the 8 reused inner areas. The five '
                  'outer areas are omitted: no outer feature, label or map is loaded; outer archives are only hashed',
    'window': '1 May-31 August 2025 (UTC day composites from temporal_stage1.day_series); June dropped without '
              'replacement',
    'valid_observation': 'day-composite SCL 4-7 and DN > 0 in all four bands (class 7 kept and its share reported)',
    'partly_cloudy_dates': 'the archived flags in masks/report.json (primary window): whole area with data, some '
                           'valid ground, > 10% of cells in SCL 8-10, not the archived reference day',
    'four_day_rule': 'median band-valid days per cell >= 4 in every training and inner area, separately for the '
                     'full series (T1, T2) and the partly cloudy subset (T1-cloudy); a failing series marks its '
                     'arms infeasible',
    'registration': 'archived 10 m EPSG:3301 grids unchanged; no image-derived shift; no day rejected. Days with '
                    '>= 90% band-valid cells are near-clear; 20-90% unverified; < 20% unverified and reported '
                    'separately; shares of valid cell-days by area for each series',
    'd2_window_day': 'the window day with the most band-valid cells over the whole area grid; the earliest UTC date '
                     'on ties. Must equal register.json validity_with_bands best_day (band-based). report.json '
                     'best_day uses SCL only and is not used',
    'summaries': 'from valid reflectances (DN - 1000) / 10000, before any standardisation. Median per band; MAD = '
                 'median |x - median| per band, unscaled; NDVI = (B08 - B04) / (B08 + B04) per date, omitted where the '
                 'denominator is exactly zero; NDVI median and IQR (75th - 25th percentile, linear interpolation). '
                 'A summary with no observations is NaN; the valid-day count is zero. No fill enters a summary',
    'common_20': 'four bands standardised per arm and per fit with the mean and std of finite cells of that fit\'s '
                 'areas only (whole area grid), missing filled with 0, trimmed to even dimensions, then the 16 '
                 'directional contrasts (jepa_compare.contrast_cells). D2 uses ridge_response.fold_bundle on the '
                 'archived scene',
    't2_extras': 'the seven extras are not standardised (HistGradientBoosting splits are unchanged by an affine '
                 'rescale)',
    'trimmed_border': 'user choice: in the trimmed last row or column every added feature is NaN, including T2\'s '
                      'seven extras and the valid-day count',
    'footprint': 'every arm predicts on the P_v4 valid footprint, including cells without temporal observations; '
                 'the original mask is kept for reporting',
    'fits': 'P_v4 218 columns, v3 power target yP, jepa_compare.sample_points (all positives, up to 12,000 negatives '
            'per area, sorted fit areas), linear_v4.hgb. Held-out components excluded from every fit including '
            'normalisation',
    'seeds': 'gate: sample seed 0 and model seed 0. User choice: A0, D2, D2-window, T1 and T2 refitted with sample '
             'and model seed s for s in 1-4 (the same s for both); counts reported as a spread. Descriptive only; '
             'can never change the gate. T1-cloudy uses seed 0 only',
    'reuse': 'seed-0 A0 and D2 are refitted as checks and must be bit-identical (values and NaN masks) to the '
             'archived maps 08a7a794, 482b8a23, dced3ff2 and 8d5a1986, or the fit stops. The archived files are '
             'scored',
    'search': 'frozen jepa-compare search with amendment 1 (jepa_compare.check_stage): 0.4/0.6 hysteresis, log10 '
              'NFA < 0, both linking steps, path length x (1 - median MOSS road probability), stop before the '
              'first path exceeding 0.5572380834475096 km per valid km2; skip rule, 60 m and 0.30485102280199244 '
              'as sensitivities. Valid area from jepa_stage0.area_inputs (P_v4 valid and finite MOSS road)',
    'hit': 'both supports and the midpoint within 40 m of one path; each eligible support pair counted once',
    'scoring_order': 'score refuses until every expected map exists and matches its hash; it first reproduces the '
                     'released counts (training A0 21 candidates / 19 shortlisted; inner A0 15 / 11, D2 14 / 14, '
                     'with the inner per-area flags) or stops; then writes a marker and never runs again',
    'gate': 'temporal_gate.advancing_arms on seed-0 counts (all candidates, primary stop shortlist): the same T1 or '
            'T2 arm must strictly beat each of A0, D2 and D2-window on both measures in both partitions. Ties fail. '
            'Nothing else can open or close it',
    'reported': 'every arm, paired differences (including T1 - D2-window), long and short runs, systems and each '
                'system omitted, the training spans outside component 1, Stage 0 diagnostics (jepa_stage0.trace), '
                'observation counts, used and allowed km, off-power km, unbridged coverage, cell AP, 60 m, skip and '
                '0.305 budget sensitivities',
    'scoring_safety': 'the marker lives in the fits directory, so another --out cannot bypass it; a second score '
                      'is refused. Before the marker, the released maps must reproduce their counts and agree with '
                      'jepa_stage0.trace span by span (candidate against all, shortlisted against primary_stop, in '
                      'span order); the output directory is created after these checks and before the marker. The '
                      'raw score_map results of every map are saved to score_raw.json, whose hash score.json '
                      'records, before any new map is traced. No count for a new map is printed until every output '
                      'is saved. If trace '
                      'and score disagree on a new map, everything is saved, the run is marked a technical failure '
                      'and the gate is withheld. After a crash only the user may remove the marker, with a dated '
                      'deviation note',
    'span_day_counts': 'for each eligible span, the valid-day count (full series and partly cloudy subset) in the cell '
                       'containing each support and the midpoint, saved beside its hit flags for every map. '
                       'Descriptive: no bins or thresholds',
    'threads': 'OPENBLAS_NUM_THREADS=4 and OMP_NUM_THREADS=4 set in the run command; values recorded in fits.json',
    'not_here': 'the separate occlusion test (no P_v4, length-only ranking) is not part of this module',
}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def registry_entries(m, aids):
    """Registry entries of the named areas, from bytes whose hash must equal the WP0 manifest's record."""
    data = rr.REGISTRY.read_bytes()
    require(hashlib.sha256(data).hexdigest() == m['registry_sha256'], 'Area registry differs from WP0')
    reg = {a['aoi_id']: a for a in json.loads(data)['aois']}
    return {a: reg[a] for a in aids}


# ---------- pure pieces (tested on synthetic data) ----------

def window_day(valid):
    """Index of the day with the most band-valid cells. Days are in date order; argmax keeps the earliest tie."""
    if not len(valid):
        raise ValueError('No days in the window')
    return int(np.argmax(valid.reshape(len(valid), -1).sum(1)))


def summaries(refl, valid):
    """(D, 4, H, W) reflectance and (D, H, W) validity -> median (4, H, W), MAD (4, H, W), NDVI median and IQR,
    valid-day count and NDVI diagnostics. Invalid observations never enter a statistic."""
    d, nb, h, w = refl.shape
    count = valid.sum(0).astype(np.int32)
    if d == 0:
        nan4, nan1 = np.full((nb, h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)
        return {'median': nan4, 'mad': nan4.copy(), 'ndvi_median': nan1, 'ndvi_iqr': nan1.copy(), 'count': count,
                'ndvi_zero_denominator': 0, 'ndvi_beyond_1': 0}
    r = np.where(valid[:, None], refl, np.nan).astype(np.float64)
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(r, axis=0)
        mad = np.nanmedian(np.abs(r - med[None]), axis=0)
        nir, red = r[:, 3], r[:, 2]
        den = nir + red
        zero = valid & (den == 0)
        ndvi = np.where(valid & (den != 0), (nir - red) / np.where(den == 0, 1.0, den), np.nan)
        nmed = np.nanmedian(ndvi, axis=0)
        q75, q25 = np.nanpercentile(ndvi, [75, 25], axis=0, method='linear')
    return {'median': med.astype(np.float32), 'mad': mad.astype(np.float32),
            'ndvi_median': nmed.astype(np.float32), 'ndvi_iqr': (q75 - q25).astype(np.float32), 'count': count,
            'ndvi_zero_denominator': int(zero.sum()), 'ndvi_beyond_1': int((np.abs(ndvi) > 1).sum())}


def extras_stack(s):
    """The seven T2 extras, (7, H, W) float32, before trimming."""
    return np.concatenate([s['mad'], s['ndvi_median'][None], s['ndvi_iqr'][None],
                           s['count'][None].astype(np.float32)], 0).astype(np.float32)


def trimmed(shape):
    """True on the last row or column removed to make the grid even."""
    h, w = shape
    mask = np.ones(shape, bool)
    mask[:h - h % 2, :w - w % 2] = False
    return mask


def normalisation(raw, fit_areas):
    """Mean and std per band over finite cells of the fit areas only. Other areas are never read."""
    stack = np.concatenate([raw[a][:, np.isfinite(raw[a]).all(0)].astype(np.float64) for a in fit_areas], axis=1)
    if not stack.shape[1]:
        raise ValueError('No finite cells in the fit areas')
    return stack.mean(1), stack.std(1)


def common20(raw, mean, std, shape):
    """Standardise, fill missing with 0, trim, then the 20 WP1 channels per cell (trimmed border NaN)."""
    z = np.nan_to_num((raw.astype(np.float64) - mean[:, None, None]) / std[:, None, None], nan=0.0)
    return jc.contrast_cells(z.astype(np.float32), shape)


def extras_cells(extras, shape):
    out = extras.transpose(1, 2, 0).astype(np.float32).copy()
    out[trimmed(shape)] = np.nan
    return out


def arm_features(arm, raw, fit_areas, areas, shapes):
    """{area: (H, W, k)} added columns for a temporal arm; normalisation fitted on fit_areas only."""
    kind = SOURCE[arm]
    mean, std = normalisation(raw[kind], fit_areas)
    out = {}
    for a in areas:
        f = common20(raw[kind][a], mean, std, shapes[a])
        if arm == 'T2':
            f = np.concatenate([f, extras_cells(raw['extras'][a], shapes[a])], axis=-1)
        out[a] = f
    return out, {'mean': mean.tolist(), 'std': std.tolist()}


def fit_plan(train, fold, inner):
    """(name, fit areas, predicted areas, partition) for the four grouped folds and the final fit."""
    ks = sorted(set(fold[a] for a in train))
    if len(ks) != FOLDS or set(fold) != set(train):
        raise ValueError('Fold assignment does not cover the training areas in four folds')
    plan = [(f'fold_{k}', [a for a in train if fold[a] != k], [a for a in train if fold[a] == k], 'train')
            for k in ks]
    return plan + [('final', list(train), list(inner), 'inner_val')]


def observation_report(valid, scl, pc):
    """Per-area counts: valid days, registration shares of valid cell-days and the class-7 share, per series."""
    frac = valid.reshape(len(valid), -1).mean(1) if len(valid) else np.zeros(0)
    out = {}
    for series, keep in (('full', np.ones(len(valid), bool)), ('partly_cloudy', pc)):
        v, f, s = valid[keep], frac[keep], scl[keep]
        total = int(v.sum())
        per_day = v.reshape(len(v), -1).sum(1)
        groups = {'near_clear_ge_90': f >= VERIFIED, 'unverified_20_90': (f >= UNVERIFIED_LOW) & (f < VERIFIED),
                  'unverified_below_20': f < UNVERIFIED_LOW}
        out[series] = {
            'days': int(len(v)), 'valid_cell_days': total,
            'median_valid_days_per_cell': float(np.median(v.sum(0))) if len(v) else 0.0,
            'min_valid_days_per_cell': int(v.sum(0).min()) if len(v) else 0,
            'days_by_group': {g: int(k.sum()) for g, k in groups.items()},
            'valid_cell_day_share_by_group': {g: (float(per_day[k].sum()) / total if total else 0.0)
                                              for g, k in groups.items()},
            'class_7_share_of_valid_cell_days': float((v & (s == 7)).sum()) / total if total else 0.0}
    return out


def four_day_rule(reports, areas):
    out = {}
    for series in ('full', 'partly_cloudy'):
        med = {a: reports[a][series]['median_valid_days_per_cell'] for a in areas}
        failing = sorted(a for a, v in med.items() if v < 4)
        out[series] = {'met': not failing, 'failing_areas': failing, 'min_median': min(med.values())}
    return out


def feasible_arms(rule):
    return {arm: (rule[SERIES_OF[arm]]['met'] if arm in SERIES_OF else True) for arm in MAIN_ARMS}


def expected_jobs(feasible):
    return [(arm, s) for arm, s in JOBS if feasible[arm]]


def name(arm, seed):
    return f'{arm}_s{seed}'


def expected_maps(jobs, fits_dir, record):
    """{(map, partition): (path, expected hash)}. Seed-0 A0 and D2 are the archived, pinned files."""
    out = {}
    for arm, s in jobs:
        for part in ('train', 'inner_val'):
            if s == 0 and (arm, part) in REUSED:
                rel = REUSED[arm, part]
                out[name(arm, s), part] = (ROOT / rel, PINNED[rel])
            else:
                f = f'{name(arm, s)}_{part}.npz'
                out[name(arm, s), part] = (fits_dir / f, record.get('maps_sha256', {}).get(f))
    return out


def check_maps(jobs, fits_dir, record, protocol_sha):
    """Refuse to score until the fit record is complete and every expected map exists with its hash."""
    require(record.get('protocol_sha256') == protocol_sha, 'Fits were not made under this protocol')
    require(record.get('complete') is True, 'Fits are incomplete: score refuses to run')
    maps = expected_maps(jobs, fits_dir, record)
    for (label, part), (path, digest) in maps.items():
        require(digest is not None, f'No recorded hash for {label} {part}: score refuses to run')
        require(path.is_file(), f'Missing map {label} {part}: score refuses to run')
        require(sha(path) == digest, f'Map changed: {label} {part}')
    return maps


def check_released(counts, flags=None, released_flags=None):
    """counts {part: {map: (all, primary)}} must equal RELEASED; inner per-area flags must match where given."""
    for part, arms in RELEASED.items():
        for arm, want in arms.items():
            got = counts[part][name(arm, 0)]
            require(tuple(got) == want, f'Released count not reproduced: {part}/{arm} {got} != {want}')
    if flags is not None:
        for arm, per_area in released_flags.items():
            for aid, rel in per_area.items():
                for key in ('all', 'primary_stop'):
                    require(flags[name(arm, 0)][aid][key] == rel[key],
                            f'Released inner flags not reproduced: {arm}/{aid}/{key}')


def thresholds(counts):
    ctrl = gate.CONTROLS
    return {part: {m: 1 + max(c[a][i] for a in ctrl) for i, m in enumerate(('all', 'primary_stop'))}
            for part, c in counts.items()}


# ---------- protocol ----------

def code_hashes():
    return {str(Path(mod.__file__).resolve().relative_to(ROOT)): sha(mod.__file__) for mod in CODE}


def check_pinned():
    for rel, digest in PINNED.items():
        require(sha(ROOT / rel) == digest, f'Pinned input changed: {rel}')


def check_protocol(stage):
    protocol = load(stage / 'protocol.json')
    require(protocol['code_sha256'] == code_hashes(), 'Source differs from the frozen protocol')
    require(protocol['pinned_sha256'] == PINNED, 'Pinned inputs differ from the frozen protocol')
    check_pinned()
    search = jc.check_stage(COMPARE / 'stage')['search']
    require(search == protocol['search'], 'Search differs from the frozen protocol')
    return protocol


def released_training_counts():
    first = BUDGET_CHECK.read_text().splitlines()[1]
    d = ast.literal_eval(first)
    return d['all'], d['historical_stop']


def freeze(out):
    require(not out.exists(), f'Choose a new directory: {out}')
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'subgrid', 'tests'], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    require(not dirty, f'Commit the code before freezing:\n{dirty}')
    check_pinned()
    m, refit, train, by_id = rr.check_inputs()
    part = m['partition_of_area']
    inner = sorted(a for a, p in part.items() if p == 'inner_val')
    registry = registry_entries(m, inner)
    for aid in inner:
        d = Path(registry[aid]['dir'])
        for n, h in m['areas'][aid]['inputs_sha256'].items():
            require(sha(d / n) == h, f'Input changed since WP0: {aid}/{n}')
    for f, h in refit['files_sha256'].items():
        require(sha(rr.REFIT / f) == h, f'P_v4 refit file changed: {f}')
    for aid in train + inner:
        require(sha(v4.CACHE / f'{aid}.npz') == refit['cache_sha256'][aid], f'P_v4 cache changed: {aid}')

    stage = jc.check_stage(COMPARE / 'stage')
    require('amendments' in stage, 'Missing amendment 1')
    search = stage['search']
    for k, v in SEARCH_EXPECTED.items():
        require(search[k] == v, f'Search constant differs: {k}')
    require(stage['pv4']['refit_files_sha256'] == refit['files_sha256'], 'Compare protocol uses another refit')
    cfits = load(COMPARE / 'fits' / 'fits.json')
    require(cfits['files_sha256']['D2_inner_val.npz'] == PINNED[REUSED['D2', 'inner_val']], 'D2 inner map differs')
    require(cfits['protocol_sha256'] == sha(COMPARE / 'stage' / 'protocol.json'), 'Compare fits from another stage')
    resp = load(RESPONSE / 'fit.json')
    require(resp['refit_sha256'] == rr.REFIT_SHA256 and resp['wp0_manifest_sha256'] == WP0_MANIFEST_SHA256
            and resp['files_sha256']['D2_train_oof.npz'] == PINNED[REUSED['D2', 'train']]
            and resp['compare_sha256'] == sha(jc.__file__), 'Grouped D2 record differs')
    fold = refit['train_oof_fold']
    for k, f in resp['folds'].items():
        require(f['held_out'] == [a for a in train if str(fold[a]) == k] and f['a0_check_max_abs_diff'] == 0,
                f'Grouped D2 fold differs: {k}')
    budget = load(RUNS / 'budget-oof-20261225' / 'budget.json')
    require(budget['oof_sha256'] == PINNED[REUSED['A0', 'train']], 'Budget not from the grouped A0 maps')

    mm = ts1.checked_masks(MASKS)                    # hashes every SCL archive (outer included; hash only)
    ts1.checked_bands(MASKS, BANDS, mm)              # hashes every band archive (outer included; hash only)
    rep = load(MASKS / 'report.json')
    reg = load(BANDS / 'register.json')
    require(rep['manifest_sha256'] == sha(MASKS / 'manifest.json') and reg['bands_sha256'] == sha(BANDS / 'bands.json'),
            'Stage 1 reports do not match their archives')
    require(rep['rules']['windows']['primary'] == ['2025-05-01', '2025-08-31'], 'Primary window differs')
    for aid in train + inner:
        require(mm['areas'][aid]['partition'] == part[aid], f'Stage 1 partition differs: {aid}')

    released = load(COMPARE / 'score_inner' / 'score_inner_val.json')
    rel_counts = {'train': {'A0': released_training_counts()},
                  'inner_val': {a: (released['table'][a]['all'], released['table'][a]['primary_stop'])
                                for a in ('A0', 'D2')}}
    require(rel_counts == {p: {a: tuple(v) for a, v in d.items()} for p, d in RELEASED.items()},
            f'Released counts differ from the task record: {rel_counts}')

    spans = {}
    for p, members in (('train', train), ('inner_val', inner)):
        pairs = [tuple(sorted(s['nodes'])) for a in members for s in m['areas'][a]['spans']]
        require(len(pairs) == len(set(pairs)), f'Duplicate support pair in {p}')
        require(len(pairs) == gate.PARTITIONS[p], f'Eligible spans differ in {p}: {len(pairs)}')
        spans[p] = len(pairs)
    sys_train = jc.systems(train, m['areas'])
    require(len(set(sys_train.values())) == m['partitions']['train']['hv_line_systems'],
            'Training system count differs from WP0')
    comps = {p: [[c['component'], [a for a in c['areas'] if a in part]] for c in m['components']
                 if c.get('partition') == p] for p in ('train', 'inner_val')}

    import rasterio
    import shapely
    import sklearn
    n_fits = len(JOBS) * (FOLDS + 1)
    protocol = {
        'created_utc': now(), 'source_commit': commit(), 'design': (
            'Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md, Stage 2 '
            'and Decisions after review; tasks/Temporal-Stage2.md'),
        'code_sha256': code_hashes(), 'pinned_sha256': PINNED,
        'libraries': {'python': sys.version, 'numpy': np.__version__, 'scikit-learn': sklearn.__version__,
                      'shapely': shapely.__version__, 'rasterio': rasterio.__version__},
        'rules': RULES, 'arms': ARMS, 'jobs': [list(j) for j in JOBS], 'spread_seeds': list(SPREAD_SEEDS),
        'gate_arms': {'controls': list(gate.CONTROLS), 'candidates': list(gate.CANDIDATES)},
        'areas': {'train': train, 'inner_val': inner}, 'train_oof_fold': fold,
        'fit_plan': [[n, f, p, q] for n, f, p, q in fit_plan(train, fold, inner)],
        'components': comps, 'systems': {'train': sys_train, 'inner_val': stage['systems']['inner_val']},
        'eligible_spans': spans, 'search': search,
        'released_counts': {p: {a: list(v) for a, v in d.items()} for p, d in RELEASED.items()},
        'reused_maps': {f'{a}/{p}': r for (a, p), r in REUSED.items()},
        'pv4_train_samples': refit['train_samples'],
        'expected_fits': n_fits,
        'expected_fit_time': ('about 3.3 h with 4 BLAS/OpenMP threads on the MacBook Pro (i9-9880H): '
                              'ridge-response fitted 8 grouped models of ~160k rows in ~12 min (~1.4 min each); '
                              f'{len(JOBS) * FOLDS} grouped fits x 1.4 min + {len(JOBS)} final fits (219,053 rows) '
                              'x ~2 min'),
    }
    out.mkdir(parents=True)
    save(out / 'protocol.json', protocol)
    print('protocol', sha(out / 'protocol.json'))
    print('areas', len(train), len(inner), 'spans', spans, 'training systems', len(set(sys_train.values())),
          'jobs', len(JOBS), 'fits', n_fits)


# ---------- features ----------

def features(stage, out):
    protocol = check_protocol(stage)
    require(not out.exists(), f'Choose a new directory: {out}')
    mm = ts1.checked_masks(MASKS)
    ts1.checked_bands(MASKS, BANDS, mm)
    rep, reg = load(MASKS / 'report.json'), load(BANDS / 'register.json')
    window = rep['rules']['windows']['primary']
    areas = protocol['areas']['train'] + protocol['areas']['inner_val']
    raw = {k: {} for k in FEATURE_FILES}
    per_area = {}
    for aid in areas:
        a = mm['areas'][aid]
        with np.load(MASKS / f'scl_{aid}.npz') as z:
            stack = z['scl']
        with np.load(BANDS / f'bands_{aid}.npz') as z:
            names, refl, valid = ts1.day_series(stack, a['items'], z['dn'], z['granule'], window)
        all_names, comp, _ = ts1.compose_days(stack, a['items'])
        keep = ts1.in_window(all_names, window)
        scl = comp[keep]
        require([n for n, k in zip(all_names, keep) if k] == names, f'Day order differs: {aid}')
        d = window_day(valid)
        require(names[d] == reg['validity_with_bands'][aid]['best_day'], f'D2-window day differs: {aid}')
        cloudy = rep['areas'][aid]['windows']['primary']['partly_cloudy_dates']
        require(set(cloudy) <= set(names), f'Partly cloudy date outside the series: {aid}')
        pc = np.isin(names, cloudy)
        full, part_cloudy = summaries(refl, valid), summaries(refl[pc], valid[pc])
        raw['window'][aid] = np.where(valid[d][None], refl[d], np.nan).astype(np.float32)
        raw['median'][aid] = full['median']
        raw['cloudy'][aid] = part_cloudy['median']
        raw['extras'][aid] = extras_stack(full)
        raw['counts'][aid] = np.stack([full['count'], part_cloudy['count']]).astype(np.int16)
        ref_day = next((r['datetime'][:10] for r in a['items'] if r['id'] == a['reference_item']), None)
        per_area[aid] = {
            'partition': a['partition'], 'days': len(names), 'partly_cloudy_days': int(pc.sum()),
            'd2_window_day': names[d], 'd2_window_valid_fraction': float(valid[d].mean()),
            'd2_window_is_reference_day': names[d] == ref_day, 'reference_day': ref_day,
            'cells_without_any_valid_day': int((full['count'] == 0).sum()),
            'cells_without_partly_cloudy_valid_day': int((part_cloudy['count'] == 0).sum()),
            'ndvi_zero_denominator_cell_days': full['ndvi_zero_denominator'],
            'ndvi_beyond_1_cell_days': full['ndvi_beyond_1'],
            **observation_report(valid, scl, pc)}
        print(aid, a['partition'], 'days', len(names), 'cloudy', int(pc.sum()), 'window day', names[d],
              'median days', per_area[aid]['full']['median_valid_days_per_cell'],
              per_area[aid]['partly_cloudy']['median_valid_days_per_cell'], flush=True)
        del refl, valid, stack
    rule = four_day_rule(per_area, areas)
    out.mkdir(parents=True)
    for k in FEATURE_FILES:
        np.savez_compressed(out / f'{k}.npz', **raw[k])
    save(out / 'result.json', {
        'created_utc': now(), 'source_commit': commit(), 'protocol_sha256': sha(stage / 'protocol.json'),
        'extras_channels': list(EXTRAS), 'four_day_rule': rule, 'feasible': feasible_arms(rule),
        'areas': per_area, 'files_sha256': {f'{k}.npz': sha(out / f'{k}.npz') for k in FEATURE_FILES}})
    print('four-day rule', rule)


def check_features(stage, feat):
    res = load(feat / 'result.json')
    require(res['protocol_sha256'] == sha(stage / 'protocol.json'), 'Features were not made under this protocol')
    require(sorted(res['files_sha256']) == sorted(f'{k}.npz' for k in FEATURE_FILES), 'Feature files incomplete')
    for f, h in res['files_sha256'].items():
        require(sha(feat / f) == h, f'Feature file changed: {f}')
    return res


# ---------- fit ----------

def training_matrix(its, pos, base, fit_areas, extra, seed):
    """Rows of the fit areas only: jepa_compare.sample_points(seed), P_v4 columns, then any added columns."""
    idx = [pos[a] for a in fit_areas]
    pts = jc.sample_points(its, idx, seed=seed)
    y = np.concatenate([its[i]['yP'][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])
    X = np.vstack([its[i]['X'][p[:, 0], p[:, 1]][:, base] for i, p in zip(idx, pts)])
    if extra is not None:
        X = np.hstack([X, np.vstack([extra[its[i]['aid']][p[:, 0], p[:, 1]] for i, p in zip(idx, pts)])])
    return X, y


def fit_unit(its, pos, base, fit_areas, predict_areas, extra, seed):
    X, y = training_matrix(its, pos, base, fit_areas, extra, seed)
    clf = v4.hgb(seed).fit(X, y)
    maps = {}
    for a in predict_areas:
        it = its[pos[a]]
        if extra is None:
            maps[a] = pv4_refit.predict(clf, it, base)
            continue
        h, w = it['shape']
        Xa = np.concatenate([it['X'][..., base], extra[a]], axis=-1).reshape(h * w, -1)
        p = clf.predict_proba(Xa)[:, 1].reshape(h, w).astype('float32')
        p[~it['valid']] = np.nan
        maps[a] = p
    return maps, {'samples': int(len(y)), 'columns': int(X.shape[1]), 'n_iter': int(clf.n_iter_)}


def identical(maps, archived):
    """(bit-identical, largest absolute difference). Same areas, shapes, NaN masks and every finite value."""
    if set(maps) - set(archived):
        return False, None
    worst = 0.0
    for a, p in maps.items():
        q = archived[a]
        if p.shape != q.shape or not np.array_equal(np.isnan(p), np.isnan(q)):
            return False, None
        if not np.array_equal(p, q, equal_nan=True):
            ok = np.isfinite(p)
            worst = max(worst, float(np.abs(p[ok].astype(np.float64) - q[ok]).max()))
            return False, worst
    return True, worst


def open_record(out, protocol_sha, features_sha, jobs):
    """New fits.json, or the existing one for a resume under the same protocol, features and jobs."""
    path = out / 'fits.json'
    if out.exists():
        require(path.is_file(), f'Not a fit directory: {out}')
        rec = load(path)
        require(rec.get('protocol_sha256') == protocol_sha, 'Resume refused: the fits were started under another '
                                                            'protocol hash')
        require(rec.get('features_sha256') == features_sha, 'Resume refused: the fits used other features')
        require(rec.get('jobs') == [list(j) for j in jobs], 'Resume refused: the job list differs')
        require(not rec.get('complete'), 'Fits already complete')
    else:
        (out / 'units').mkdir(parents=True)
        rec = {'created_utc': now(), 'protocol_sha256': protocol_sha, 'features_sha256': features_sha,
               'jobs': [list(j) for j in jobs], 'units': {}, 'sessions': [], 'complete': False}
    rec['sessions'].append({'started_utc': now(), 'source_commit': commit(),
                            'threads': {k: os.environ.get(k) for k in THREAD_VARS}})
    save(path, rec)
    return rec


def fit(stage, feat, out):
    protocol = check_protocol(stage)
    res = check_features(stage, feat)
    jobs = expected_jobs(res['feasible'])
    m, refit, train, by_id = rr.check_inputs()
    inner = protocol['areas']['inner_val']
    require(train == protocol['areas']['train'] == sorted(train), 'Training areas differ')
    hashed = registry_entries(m, train + inner)
    require(all(by_id[a] == hashed[a] for a in train), 'Training registry entries differ')
    by_id = {**by_id, **{a: hashed[a] for a in inner}}
    its = rr.training_items(train, refit) + rr.training_items(inner, refit)
    pos = {it['aid']: i for i, it in enumerate(its)}
    base = pv4_refit.cols(its)
    require(len(base) == 218, 'Expected 218 P_v4 columns')
    shapes = {it['aid']: it['shape'] for it in its}
    raw = {}
    for k in KINDS:
        with np.load(feat / f'{k}.npz') as z:
            require(sorted(z.files) == sorted(train + inner), f'Feature areas differ: {k}')
            raw[k] = {a: z[a] for a in z.files}
    archived = {key: np.load(ROOT / rel) for key, rel in REUSED.items()}

    rec_path = out / 'fits.json'
    rec = open_record(out, sha(stage / 'protocol.json'), sha(feat / 'result.json'), jobs)

    def done(key):
        u = rec['units'].get(key)
        f = out / 'units' / f'{key}.npz'
        return u is not None and f.is_file() and sha(f) == u['sha256']

    for fname, fit_areas, predict_areas, part in fit_plan(train, refit['train_oof_fold'], inner):
        require(fit_areas == sorted(fit_areas) and set(fit_areas) <= set(train)
                and not set(fit_areas) & set(predict_areas), f'Fit areas wrong in {fname}')
        require(fname != 'final' or fit_areas == train, 'The final fit must use the sorted 16 training areas')
        for arm in MAIN_ARMS:
            pending = [s for a, s in jobs if a == arm and not done(f'{fname}__{name(arm, s)}')]
            if not pending:
                continue
            areas = fit_areas + predict_areas
            if arm == 'A0':
                extra, norm = None, None
            elif arm == 'D2':
                x, mean, std = rr.fold_bundle(by_id, areas, fit_areas)
                extra = {a: jc.contrast_cells(x[a], shapes[a]) for a in areas}
                norm = {'mean': mean, 'std': std}
                del x
            else:
                extra, norm = arm_features(arm, raw, fit_areas, areas, shapes)
            for s in pending:
                key = f'{fname}__{name(arm, s)}'
                maps, info = fit_unit(its, pos, base, fit_areas, predict_areas, extra, s)
                if s == 0 and (arm, part) in REUSED:
                    ok, worst = identical(maps, archived[arm, part])
                    require(ok, f'Seed-0 {arm} refit differs from the archived map in {fname}: {worst}')
                    info['reproduces'] = REUSED[arm, part]
                np.savez_compressed(out / 'units' / f'{key}.npz', **maps)
                rec['units'][key] = {'fit': fname, 'arm': arm, 'seed': s, 'fit_areas': fit_areas,
                                     'predicted': predict_areas, 'normalisation': norm, **info,
                                     'sha256': sha(out / 'units' / f'{key}.npz')}
                save(rec_path, rec)
                print(now()[:19], key, info, flush=True)
            del extra

    rec['maps_sha256'] = {}
    for arm, s in jobs:
        for part, fits_ in (('train', [f'fold_{k}' for k in range(FOLDS)]), ('inner_val', ['final'])):
            if s == 0 and (arm, part) in REUSED:
                continue
            merged = {}
            for fname in fits_:
                with np.load(out / 'units' / f'{fname}__{name(arm, s)}.npz') as z:
                    merged.update({a: z[a] for a in z.files})
            f = f'{name(arm, s)}_{part}.npz'
            np.savez_compressed(out / f, **merged)
            rec['maps_sha256'][f] = sha(out / f)
    rec['complete'] = True
    rec['completed_utc'] = now()
    save(rec_path, rec)
    print('fits complete', sha(rec_path))


# ---------- score ----------

def count_table(per_area, meta):
    """Counts and sums for one map over a partition. per_area {aid: score_map output}; meta in span order."""
    order = list(dict.fromkeys(s['area'] for s in meta))
    if set(order) - set(per_area):
        raise ValueError('Scores missing for an area with spans')
    flags = {k: np.concatenate([np.array(per_area[a][k], bool) for a in order]) if order else np.zeros(0, bool)
             for k in COUNT_KEYS}
    strata = np.array([s['stratum'] for s in meta])
    systems = np.array([s['system'] for s in meta])
    comp = np.array([s['component'] for s in meta])
    row = {k: int(v.sum()) for k, v in flags.items()}
    for k in ('all', 'primary_stop'):
        for st in ('long', 'short'):
            row[f'{k}_{st}'] = int(flags[k][strata == st].sum())
        row[f'{k}_without_component_1'] = int(flags[k][comp != 1].sum())
        row[f'{k}_by_system'] = {s: int(flags[k][systems == s].sum()) for s in sorted(set(systems))}
        row[f'{k}_omitting_system'] = {s: int(flags[k][systems != s].sum()) for s in sorted(set(systems))}
    for k in SUM_KEYS:
        row[k] = float(sum(per_area[a][k] for a in per_area))
    row['empty_shortlists'] = int(sum(per_area[a]['empty_shortlist'] for a in per_area))
    return row, flags


def paired(tables, flags, a, b):
    out = {k: tables[a][k] - tables[b][k] for k in COUNT_KEYS + ('all_without_component_1',
                                                                  'primary_stop_without_component_1')}
    for k in ('all', 'primary_stop'):
        out[f'{k}_gains'] = int((flags[a][k] & ~flags[b][k]).sum())
        out[f'{k}_losses'] = int((~flags[a][k] & flags[b][k]).sum())
        out[f'{k}_omitting_system'] = {s: tables[a][f'{k}_omitting_system'][s] - tables[b][f'{k}_omitting_system'][s]
                                       for s in tables[a][f'{k}_omitting_system']}
    return out


def write_csv(path, rows):
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def span_day_counts(counts, spans, transform, shape):
    """Valid-day counts (full series, partly cloudy subset) in the cell containing each support and the midpoint.
    None where a position lies off the grid. Descriptive only."""
    rows = []
    for s in spans:
        a, b = np.asarray(s['a'], float), np.asarray(s['b'], float)
        r, c, ok = v4.xy_to_rc(np.array([a, (a + b) / 2, b]), transform, shape)
        row = {}
        for k, series in enumerate(('full', 'partly_cloudy')):
            for j, where in enumerate(('a', 'mid', 'b')):
                row[f'valid_days_{series}_{where}'] = int(counts[k, r[j], c[j]]) if ok[j] else None
        rows.append(row)
    return rows


def totals(per_area):
    return (int(sum(sum(v['all']) for v in per_area.values())),
            int(sum(sum(v['primary_stop']) for v in per_area.values())))


def trace_agrees(rows, per_area, meta):
    """Span by span in span order: trace candidate against score all, shortlisted against primary_stop."""
    if [(r['area'], r['pair']) for r in rows] != [(s['area'], s['pair']) for s in meta]:
        return False
    order = list(dict.fromkeys(s['area'] for s in meta))
    for key, stage in (('all', 'candidate'), ('primary_stop', 'shortlisted')):
        scored = [bool(x) for a in order for x in per_area[a][key]]
        if scored != [bool(r[stage]) for r in rows]:
            return False
    return True


def gate_decision(tables, feasible, disagreements):
    """The gate from seed-0 A0, D2, D2-window, T1 and T2 only. Withheld after a technical failure."""
    arms = gate.CONTROLS + gate.CANDIDATES
    counts = {p: {a: (tables[p][name(a, 0)]['all'], tables[p][name(a, 0)]['primary_stop'])
                  for a in arms if name(a, 0) in tables[p]} for p in PARTS}
    out = {'counts': {p: {a: list(v) for a, v in c.items()} for p, c in counts.items()},
           'note': 'seed 0 only; seeds 1-4 and T1-cloudy are descriptive and do not enter'}
    if disagreements:
        return {**out, 'status': 'technical failure: gate withheld', 'disagreements': disagreements,
                'thresholds': None, 'advancing_arms': None}
    if not all(feasible[a] for a in gate.CANDIDATES):
        return {**out, 'status': 'infeasible: a candidate series failed the four-day rule', 'thresholds': None,
                'advancing_arms': None}
    return {**out, 'status': 'complete', 'thresholds': thresholds(counts),
            'advancing_arms': list(gate.advancing_arms(counts))}


class Scorer:
    """The frozen search on the 16 training and 8 inner areas. Reads no outer feature, label or map."""

    def __init__(self, protocol, maps, feat):
        self.digests = {}
        self.maps = maps
        self.search = protocol['search']
        m = load(self.inputs(jc.WP0 / 'split_manifest.json', WP0_MANIFEST_SHA256))
        refit = load(self.inputs(jc.REFIT / 'refit.json', rr.REFIT_SHA256))
        self.m = m
        self.parts = {p: protocol['areas'][p] for p in PARTS}
        registry = registry_entries(m, self.parts['train'] + self.parts['inner_val'])
        comp_of = {a: c['component'] for c in m['components'] for a in c['areas']}
        self.components = protocol['components']
        self.context, self.meta, self.days = {}, {}, {}
        with np.load(feat / 'counts.npz') as z:
            counts = {a: z[a] for a in self.parts['train'] + self.parts['inner_val']}
        for p, members in self.parts.items():
            self.meta[p], self.days[p] = [], []
            for aid in members:
                item, power = s0.area_inputs(registry[aid], m['areas'][aid], refit, self.inputs)
                _, hv = jc.osm_lines(registry[aid])
                t = item['transform']
                km2 = float(item['valid'].sum()) * abs(t[0] * t[4]) / 1e6
                self.context[aid] = (item, power, hv, km2)
                spans = m['areas'][aid]['spans']
                self.meta[p] += [{'area': aid, 'way': s['way'], 'pair': '-'.join(map(str, sorted(s['nodes']))),
                                  'stratum': s['stratum'], 'component': comp_of[aid],
                                  'system': protocol['systems'][p][str(s['way'])]} for s in spans]
                self.days[p] += span_day_counts(counts[aid], spans, t, item['valid'].shape)
        self.released = load(self.inputs(COMPARE / 'score_inner' / 'score_inner_val.json',
                                         PINNED['runs/jepa-compare-20261225/score_inner/score_inner_val.json']))
        self.inputs(jc.WP0 / 'weak_labels.npz', WP0_LABELS_SHA256)
        self.labels = np.load(jc.WP0 / 'weak_labels.npz')     # lazy: only training and inner keys are read
        self.baseline = {}

    def inputs(self, path, expected=None):
        d = sha(path)
        require(expected is None or d == expected, f'Input changed: {path}')
        self.digests[str(Path(path).relative_to(ROOT))] = d
        return path

    def released_flags(self):
        return {a: self.released['per_map'][a] for a in ('A0', 'D2')}

    def flags(self, label, p):
        per = {}
        with np.load(self.maps[label, p][0]) as z:
            require(sorted(z.files) == sorted(self.parts[p]), f'Wrong areas in {label} {p}')
            for aid in self.parts[p]:
                item, power, hv, km2 = self.context[aid]
                per[aid] = jc.score_map(item, z[aid], self.m['areas'][aid]['spans'], power, hv, km2, self.search)
        return per

    def trace(self, label, p):
        """jepa_stage0 diagnostics, paired with seed-0 A0 of the same partition (traced first)."""
        traced, costs = [], []
        with np.load(self.maps[label, p][0]) as z:
            for aid in self.parts[p]:
                item, power, _, _ = self.context[aid]
                rows, area = s0.trace(item, z[aid], self.m['areas'][aid]['spans'], power, self.search)
                costs.append({'partition': p, 'map': label, 'area': aid, **area})
                meta = [x for x in self.meta[p] if x['area'] == aid]
                traced += [{'partition': p, 'map': label, **mt, **row} for mt, row in zip(meta, rows, strict=True)]
        if p not in self.baseline:
            require(label == 'A0_s0', 'Trace A0 first')
            self.baseline[p] = traced
        return s0.summarise(traced, costs, self.baseline[p]), traced

    def cell_ap(self, label, p):
        members = self.parts[p]
        comps = [(k, [a for a in mem if a in members]) for k, mem in self.components[p]]
        with np.load(self.maps[label, p][0]) as z:
            rows, mean = component_ap({a: np.nan_to_num(wp1.even(z[a])) for a in members}, self.labels, comps)
        return {'mean': mean, 'by_component': rows}


RELEASED_MAPS = (('A0_s0', 'train'), ('A0_s0', 'inner_val'), ('D2_s0', 'inner_val'))


def run_score(scorer, labels, feasible, marker, marker_text, out, provenance):
    """Released maps first, then the output directory and the marker, then every new map, whose raw scores are
    saved before any new map is traced. Saves everything before printing any new count."""
    per_map = {p: {} for p in PARTS}
    stage0 = {p: {} for p in PARTS}
    trace_rows = []
    for label, p in RELEASED_MAPS:
        per_map[p][label] = scorer.flags(label, p)
    first = {p: {label: totals(per) for label, per in d.items()} for p, d in per_map.items()}
    check_released(first, per_map['inner_val'], scorer.released_flags())
    for label, p in RELEASED_MAPS:
        summary, rows = scorer.trace(label, p)
        require(trace_agrees(rows, per_map[p][label], scorer.meta[p]),
                f'Trace and score disagree on released map {label} {p}')
        stage0[p][label] = summary
        trace_rows += rows
    out.mkdir(parents=True)
    marker.write_text(marker_text)
    print('released counts reproduced and traced', first, flush=True)

    for label, p in labels:
        if label not in per_map[p]:
            per_map[p][label] = scorer.flags(label, p)
            print('scored', p, label, flush=True)              # no counts until every output is saved
    save(out / 'score_raw.json', {'note': 'raw jepa_compare.score_map output per partition, map and area, saved '
                                          'before any new map is traced', 'per_map': per_map})
    raw_sha = sha(out / 'score_raw.json')
    disagreements = []
    for p in PARTS:
        for arm in MAIN_ARMS:
            label = name(arm, 0)
            if label in per_map[p] and label not in stage0[p]:
                summary, rows = scorer.trace(label, p)
                stage0[p][label] = summary
                trace_rows += rows
                if not trace_agrees(rows, per_map[p][label], scorer.meta[p]):
                    disagreements.append({'partition': p, 'map': label})

    summary, span_rows, tables_all = {}, [], {}
    for p in PARTS:
        tables, flags = {}, {}
        for label in per_map[p]:
            tables[label], flags[label] = count_table(per_map[p][label], scorer.meta[p])
        tables_all[p] = tables
        seed0 = [name(a, 0) for a in MAIN_ARMS if name(a, 0) in tables]
        pairs = {f'{a} - {b}': paired(tables, flags, a, b) for i, a in enumerate(seed0) for b in seed0[:i]}
        spread, spread_pairs = {}, {}
        for arm in SPREAD_ARMS:
            ls = [name(arm, s) for s in (0,) + SPREAD_SEEDS if name(arm, s) in tables]
            if ls:
                spread[arm] = {}
                for k in ('all', 'primary_stop'):
                    v = [tables[x][k] for x in ls]
                    spread[arm][k] = {'by_seed': v, 'min': min(v), 'max': max(v), 'mean': float(np.mean(v)),
                                      'sd': float(np.std(v, ddof=1)) if len(v) > 1 else None}
        for cand in gate.CANDIDATES:
            for ctrl in gate.CONTROLS:
                ok = [s for s in (0,) + SPREAD_SEEDS if name(cand, s) in tables and name(ctrl, s) in tables]
                spread_pairs[f'{cand} - {ctrl}'] = {k: [tables[name(cand, s)][k] - tables[name(ctrl, s)][k]
                                                        for s in ok] for k in ('all', 'primary_stop')}
        for label in per_map[p]:
            for k, (mt, days) in enumerate(zip(scorer.meta[p], scorer.days[p], strict=True)):
                span_rows.append({'partition': p, 'map': label, **mt,
                                  **{key: int(flags[label][key][k]) for key in COUNT_KEYS}, **days})
        summary[p] = {'spans': len(scorer.meta[p]), 'tables': tables, 'paired': pairs,
                      'cell_ap': {label: scorer.cell_ap(label, p) for label in seed0},
                      'seed_spread': spread, 'seed_spread_paired': spread_pairs, 'stage0': stage0[p]}
    decision = gate_decision(tables_all, feasible, disagreements)
    write_csv(out / 'spans.csv', span_rows)
    write_csv(out / 'trace_spans.csv', trace_rows)
    save(out / 'score.json', {**provenance, 'inputs_sha256': scorer.digests,
                              'released_reproduced': {p: {k: list(v) for k, v in d.items()} for p, d in first.items()},
                              'gate': decision, 'partitions': summary,
                              'outputs_sha256': {'score_raw.json': raw_sha,
                                                 **{f: sha(out / f) for f in ('spans.csv', 'trace_spans.csv')}}})
    print('saved', out)
    if disagreements:
        raise SystemExit(f'Technical failure: trace and score disagree on {disagreements}. Outputs saved; gate '
                         'withheld')
    print('gate', decision['status'], decision['advancing_arms'])
    for p in PARTS:
        print(p, decision['counts'][p])
    return decision


def score(stage, feat, fits, out):
    protocol = check_protocol(stage)
    res = check_features(stage, feat)
    marker = fits / MARKER
    if marker.exists():
        raise SystemExit(f'Already scored; refused whatever the --out. {marker.read_text()}')
    jobs = expected_jobs(res['feasible'])
    rec_path = fits / 'fits.json'
    require(rec_path.is_file(), 'No fit record: score refuses to run')
    rec = load(rec_path)
    require(rec.get('features_sha256') == sha(feat / 'result.json'), 'Fits from other features')
    maps = check_maps(jobs, fits, rec, sha(stage / 'protocol.json'))
    require(not out.exists(), f'Choose a new directory: {out}')
    provenance = {'created_utc': now(), 'source_commit': commit(), 'protocol_sha256': sha(stage / 'protocol.json'),
                  'features_sha256': sha(feat / 'result.json'), 'fits_sha256': sha(rec_path),
                  'observations': {'four_day_rule': res['four_day_rule'], 'areas': res['areas']}}
    text = MARKER_NOTE.format(time=now(), protocol=provenance['protocol_sha256'])
    run_score(Scorer(protocol, maps, feat), list(maps), res['feasible'], marker, text, out, provenance)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('freeze').add_argument('--out', type=Path, required=True)
    f = sub.add_parser('features')
    for k in ('stage', 'out'):
        f.add_argument(f'--{k}', type=Path, required=True)
    f = sub.add_parser('fit')
    for k in ('stage', 'features', 'out'):
        f.add_argument(f'--{k}', type=Path, required=True)
    f = sub.add_parser('score')
    for k in ('stage', 'features', 'fits', 'out'):
        f.add_argument(f'--{k}', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'freeze':
        freeze(args.out)
    elif args.cmd == 'features':
        features(args.stage, args.out)
    elif args.cmd == 'fit':
        fit(args.stage, args.features, args.out)
    else:
        score(args.stage, args.features, args.fits, args.out)


if __name__ == '__main__':
    main()
