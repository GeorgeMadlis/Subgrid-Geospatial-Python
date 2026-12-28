"""Synthetic tests for the Stage 2 screen. No archived series, map, label or score is read."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from subgrid import temporal_stage2 as t2


def series(values, valid):
    """values (D, H, W) used for every band; validity (D, H, W)."""
    v = np.asarray(values, np.float32)
    valid = np.asarray(valid, bool)
    refl = np.repeat(v[:, None], 4, axis=1)
    refl[np.broadcast_to(~valid[:, None], refl.shape)] = np.nan
    return refl, valid


class SummaryTests(unittest.TestCase):
    def test_median_and_mad_ignore_gaps(self):
        # One cell, five days, two of them invalid with values that would change the result if used.
        refl, valid = series([[[0.1]], [[9.0]], [[0.3]], [[0.2]], [[-5.0]]],
                             [[[True]], [[False]], [[True]], [[True]], [[False]]])
        refl[np.broadcast_to(~valid[:, None], refl.shape)] = 9.0   # invalid values must not enter, even if finite
        s = t2.summaries(refl, valid)
        np.testing.assert_allclose(s['median'][:, 0, 0], 0.2, rtol=1e-6)
        np.testing.assert_allclose(s['mad'][:, 0, 0], 0.1, rtol=1e-5)    # unscaled: median |x - 0.2|
        self.assertEqual(int(s['count'][0, 0]), 3)

    def test_zero_valid_days(self):
        refl, valid = series(np.ones((3, 1, 2)) * 0.2, [[[True, False]]] * 3)
        s = t2.summaries(refl, valid)
        self.assertTrue(np.isnan(s['median'][:, 0, 1]).all() and np.isnan(s['mad'][:, 0, 1]).all())
        self.assertTrue(np.isnan(s['ndvi_median'][0, 1]) and np.isnan(s['ndvi_iqr'][0, 1]))
        self.assertEqual(int(s['count'][0, 1]), 0)
        self.assertEqual(int(s['count'][0, 0]), 3)
        # An empty subset (no partly cloudy day) gives NaN summaries and a zero count everywhere.
        e = t2.summaries(refl[:0], valid[:0])
        self.assertTrue(np.isnan(e['median']).all() and np.isnan(e['ndvi_iqr']).all())
        self.assertTrue((e['count'] == 0).all() and e['count'].shape == (1, 2))
        extras = t2.extras_stack(e)
        self.assertTrue(np.isnan(extras[:6]).all() and (extras[6] == 0).all())

    def test_ndvi_zero_denominator_is_omitted(self):
        refl = np.zeros((3, 4, 1, 1), np.float32)
        refl[:, 2, 0, 0] = [0.05, 0.1, 0.1]         # red
        refl[:, 3, 0, 0] = [-0.05, 0.3, 0.5]        # NIR; day 0 has B08 + B04 == 0
        valid = np.ones((3, 1, 1), bool)
        s = t2.summaries(refl, valid)
        ndvi = [0.2 / 0.4, 0.4 / 0.6]
        self.assertAlmostEqual(float(s['ndvi_median'][0, 0]), float(np.median(ndvi)), places=6)
        self.assertAlmostEqual(float(s['ndvi_iqr'][0, 0]), float(np.subtract(*np.percentile(ndvi, [75, 25]))),
                               places=6)
        self.assertEqual(s['ndvi_zero_denominator'], 1)
        self.assertEqual(int(s['count'][0, 0]), 3)   # the day still counts as a valid observation

    def test_ndvi_iqr_uses_linear_interpolation(self):
        refl = np.zeros((4, 4, 1, 1), np.float32)
        refl[:, 2] = 0.1
        refl[:, 3, 0, 0] = [0.1, 0.3, 0.5, 0.9]
        s = t2.summaries(refl, np.ones((4, 1, 1), bool))
        nd = (refl[:, 3, 0, 0].astype(float) - 0.1) / (refl[:, 3, 0, 0] + 0.1)
        q75, q25 = np.percentile(nd, [75, 25], method='linear')
        self.assertAlmostEqual(float(s['ndvi_iqr'][0, 0]), q75 - q25, places=6)


class DayTests(unittest.TestCase):
    def test_window_day_earliest_on_ties(self):
        valid = np.zeros((4, 2, 2), bool)
        valid[1] = True
        valid[3] = True                             # tie at 4 cells: the earlier day wins
        valid[2, 0] = True
        self.assertEqual(t2.window_day(valid), 1)
        valid[3, :, :] = True
        valid[1, 0, 0] = False
        self.assertEqual(t2.window_day(valid), 3)

    def test_window_day_needs_a_day(self):
        with self.assertRaises(ValueError):
            t2.window_day(np.zeros((0, 2, 2), bool))

    def test_registration_groups_and_class_7(self):
        valid = np.zeros((3, 1, 10), bool)
        valid[0] = True                             # 100%: near-clear
        valid[1, 0, :5] = True                      # 50%: unverified
        valid[2, 0, :1] = True                      # 10%: below 20%
        scl = np.where(valid, 4, 9).astype(np.uint8)
        scl[0, 0, 0] = 7
        r = t2.observation_report(valid, scl, np.array([False, True, True]))
        full = r['full']
        self.assertEqual(full['valid_cell_days'], 16)
        self.assertEqual(full['days_by_group'], {'near_clear_ge_90': 1, 'unverified_20_90': 1,
                                                 'unverified_below_20': 1})
        np.testing.assert_allclose(list(full['valid_cell_day_share_by_group'].values()), [10 / 16, 5 / 16, 1 / 16])
        self.assertAlmostEqual(full['class_7_share_of_valid_cell_days'], 1 / 16)
        self.assertEqual(r['partly_cloudy']['valid_cell_days'], 6)

    def test_four_day_rule_marks_series_infeasible(self):
        reports = {'a': {'full': {'median_valid_days_per_cell': 15.0},
                         'partly_cloudy': {'median_valid_days_per_cell': 4.0}},
                   'b': {'full': {'median_valid_days_per_cell': 20.0},
                         'partly_cloudy': {'median_valid_days_per_cell': 3.0}}}
        rule = t2.four_day_rule(reports, ['a', 'b'])
        self.assertTrue(rule['full']['met'])
        self.assertEqual(rule['partly_cloudy']['failing_areas'], ['b'])
        feas = t2.feasible_arms(rule)
        self.assertFalse(feas['T1-cloudy'])
        self.assertTrue(feas['T1'] and feas['T2'] and feas['D2-window'] and feas['A0'])
        self.assertNotIn(('T1-cloudy', 0), t2.expected_jobs(feas))


class FeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.shape = (6, 7)                          # odd width: the last column is trimmed
        self.raw = {k: {} for k in t2.KINDS}
        for a, shift in (('fit_a', 0.0), ('fit_b', 0.1), ('held', 50.0)):
            self.raw['median'][a] = (rng.random((4, *self.shape)) + shift).astype(np.float32)
            ex = rng.random((7, *self.shape)).astype(np.float32)
            ex[6] = 3.0
            self.raw['extras'][a] = ex
        self.raw['median']['fit_a'][:, 0, 0] = np.nan

    def test_normalisation_uses_fit_areas_only(self):
        mean, std = t2.normalisation(self.raw['median'], ['fit_a', 'fit_b'])
        cells = np.concatenate([self.raw['median'][a].reshape(4, -1) for a in ('fit_a', 'fit_b')], axis=1)
        cells = cells[:, np.isfinite(cells).all(0)].astype(np.float64)
        np.testing.assert_allclose(mean, cells.mean(1))
        np.testing.assert_allclose(std, cells.std(1))
        # The held-out area is never read: removing it changes nothing, and its extreme values do not leak.
        only = {a: self.raw['median'][a] for a in ('fit_a', 'fit_b')}
        np.testing.assert_array_equal(t2.normalisation(only, ['fit_a', 'fit_b'])[0], mean)
        self.assertTrue((mean < 2).all())

    def test_trimmed_column_is_nan_in_every_added_feature(self):
        shapes = {a: self.shape for a in self.raw['median']}
        f, norm = t2.arm_features('T2', self.raw, ['fit_a', 'fit_b'], ['fit_a', 'held'], shapes)
        self.assertEqual(f['held'].shape, (*self.shape, 27))
        self.assertTrue(np.isnan(f['held'][:, -1, :]).all())          # all 27, including the valid-day count
        self.assertFalse(np.isnan(f['held'][:, :-1, :]).any())
        np.testing.assert_array_equal(f['held'][:, :-1, -1], 3.0)     # count is unscaled
        # A missing summary is zero-filled in the common 20 columns only.
        self.assertFalse(np.isnan(f['fit_a'][0, 0, :20]).any())
        self.assertEqual(f['fit_a'][0, 0, 0], 0.0)
        t1, _ = t2.arm_features('T1', self.raw, ['fit_a', 'fit_b'], ['held'], shapes)
        self.assertEqual(t1['held'].shape[-1], 20)
        np.testing.assert_array_equal(t1['held'], f['held'][..., :20])

    def test_trimmed_mask(self):
        m = t2.trimmed((5, 4))
        self.assertTrue(m[-1].all() and not m[:-1].any())


class PlanTests(unittest.TestCase):
    def test_folds_exclude_held_areas_and_final_predicts_inner_only(self):
        train = [f't{i}' for i in range(8)]
        fold = {a: i % 4 for i, a in enumerate(train)}
        plan = t2.fit_plan(train, fold, ['i0', 'i1'])
        self.assertEqual([p[0] for p in plan], ['fold_0', 'fold_1', 'fold_2', 'fold_3', 'final'])
        held = []
        for fname, fit_areas, predicted, part in plan[:4]:
            self.assertFalse(set(fit_areas) & set(predicted))
            self.assertEqual(sorted(fit_areas + predicted), train)
            self.assertEqual(part, 'train')
            held += predicted
        self.assertEqual(sorted(held), train)
        self.assertEqual(plan[4][1:], (train, ['i0', 'i1'], 'inner_val'))
        with self.assertRaises(ValueError):
            t2.fit_plan(train, {**fold, 't0': 9}, [])

    def test_jobs(self):
        self.assertEqual(len(t2.JOBS), 26)
        self.assertEqual([s for a, s in t2.JOBS if a == 'T1-cloudy'], [0])
        self.assertEqual(sorted(s for a, s in t2.JOBS if a == 'D2-window'), [0, 1, 2, 3, 4])


class RefusalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.fits = Path(self.tmp.name)
        self.jobs = [('A0', 0), ('T1', 0)]
        self.rec = {'protocol_sha256': 'p', 'complete': True, 'maps_sha256': {}}

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, f, content=b'x'):
        (self.fits / f).write_bytes(content)
        self.rec['maps_sha256'][f] = t2.sha(self.fits / f)

    def test_refuses_until_every_map_exists_and_matches(self):
        # The reused seed-0 A0 maps are temporary files under a temporary ROOT: no runs/ directory is read.
        root = Path(self.tmp.name) / 'root'
        pinned = {}
        for arm, part in (('A0', 'train'), ('A0', 'inner_val')):
            rel = t2.REUSED[arm, part]
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(f'archived {arm} {part}'.encode())
            pinned[rel] = t2.sha(root / rel)
        with patch.object(t2, 'ROOT', root), patch.object(t2, 'PINNED', pinned):
            with self.assertRaisesRegex(SystemExit, 'another|not made'):
                t2.check_maps(self.jobs, self.fits, {**self.rec, 'protocol_sha256': 'q'}, 'p')
            with self.assertRaisesRegex(SystemExit, 'incomplete'):
                t2.check_maps(self.jobs, self.fits, {**self.rec, 'complete': False}, 'p')
            with self.assertRaisesRegex(SystemExit, 'No recorded hash for T1_s0 train'):
                t2.check_maps(self.jobs, self.fits, self.rec, 'p')
            self.write('T1_s0_train.npz')
            self.write('T1_s0_inner_val.npz')
            (self.fits / 'T1_s0_inner_val.npz').unlink()
            with self.assertRaisesRegex(SystemExit, 'Missing map T1_s0 inner_val'):
                t2.check_maps(self.jobs, self.fits, self.rec, 'p')
            (self.fits / 'T1_s0_inner_val.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(SystemExit, 'Map changed: T1_s0 inner_val'):
                t2.check_maps(self.jobs, self.fits, self.rec, 'p')
            self.write('T1_s0_inner_val.npz', b'changed')
            maps = t2.check_maps(self.jobs, self.fits, self.rec, 'p')
            self.assertEqual(maps['A0_s0', 'train'], (root / t2.REUSED['A0', 'train'],
                                                      pinned[t2.REUSED['A0', 'train']]))
            self.assertEqual(maps['T1_s0', 'inner_val'][0], self.fits / 'T1_s0_inner_val.npz')
            rel = t2.REUSED['A0', 'inner_val']
            (root / rel).write_bytes(b'changed archive')
            with self.assertRaisesRegex(SystemExit, 'Map changed: A0_s0 inner_val'):
                t2.check_maps(self.jobs, self.fits, self.rec, 'p')
            (root / rel).unlink()
            with self.assertRaisesRegex(SystemExit, 'Missing map A0_s0 inner_val'):
                t2.check_maps(self.jobs, self.fits, self.rec, 'p')

    def test_score_refuses_before_fits_are_complete(self):
        stage, feat, out = (self.fits / n for n in ('stage', 'feat', 'out'))
        for d in (stage, feat):
            d.mkdir()
            (d / 'protocol.json').write_text('{}')
            (d / 'result.json').write_text('{}')
        feasible = {'feasible': {a: True for a in t2.MAIN_ARMS}}
        with patch.object(t2, 'check_protocol', return_value={}), \
                patch.object(t2, 'check_features', return_value=feasible):
            with self.assertRaisesRegex(SystemExit, 'No fit record'):
                t2.score(stage, feat, self.fits, out)
            t2.save(self.fits / 'fits.json', {'protocol_sha256': t2.sha(stage / 'protocol.json'),
                                              'features_sha256': t2.sha(feat / 'result.json'), 'complete': False})
            with self.assertRaisesRegex(SystemExit, 'incomplete'):
                t2.score(stage, feat, self.fits, out)
        self.assertFalse(out.exists())
        self.assertFalse((self.fits / 'SCORED').exists())

    def test_released_counts_must_be_reproduced(self):
        good = {'train': {'A0_s0': (21, 19)}, 'inner_val': {'A0_s0': (15, 11), 'D2_s0': (14, 14)}}
        t2.check_released(good)
        for part, label, bad in (('train', 'A0_s0', (21, 18)), ('inner_val', 'D2_s0', (15, 14))):
            counts = {p: dict(v) for p, v in good.items()}
            counts[part][label] = bad
            with self.assertRaisesRegex(SystemExit, 'not reproduced'):
                t2.check_released(counts)
        flags = {'A0_s0': {'x': {'all': [True], 'primary_stop': [False]}}}
        t2.check_released(good, flags, {'A0': {'x': {'all': [True], 'primary_stop': [False]}}})
        with self.assertRaisesRegex(SystemExit, 'flags'):
            t2.check_released(good, flags, {'A0': {'x': {'all': [True], 'primary_stop': [True]}}})

    def test_thresholds_are_one_above_the_best_control(self):
        c = {'train': {'A0': (21, 19), 'D2': (23, 18), 'D2-window': (20, 20), 'T1': (0, 0), 'T2': (0, 0)}}
        self.assertEqual(t2.thresholds(c), {'train': {'all': 24, 'primary_stop': 21}})


class TableTests(unittest.TestCase):
    def test_counts_strata_and_pairs(self):
        meta = [{'area': 'a', 'stratum': 'long', 'system': 'S0', 'component': 1},
                {'area': 'a', 'stratum': 'short', 'system': 'S1', 'component': 1},
                {'area': 'b', 'stratum': 'short', 'system': 'S1', 'component': 2}]

        def area(flags):
            d = {k: list(flags) for k in t2.COUNT_KEYS}
            d.update({k: 1.0 for k in t2.SUM_KEYS}, empty_shortlist=False)
            return d
        x = {'a': area([True, False]), 'b': area([True])}
        y = {'a': area([False, True]), 'b': area([True])}
        tx, fx = t2.count_table(x, meta)
        ty, fy = t2.count_table(y, meta)
        self.assertEqual((tx['all'], tx['all_long'], tx['all_short'], tx['all_without_component_1']), (2, 1, 1, 1))
        self.assertEqual(tx['all_omitting_system'], {'S0': 1, 'S1': 1})
        self.assertEqual(tx['primary_stop_km'], 2.0)
        d = t2.paired({'x': tx, 'y': ty}, {'x': fx, 'y': fy}, 'x', 'y')
        self.assertEqual((d['all'], d['all_gains'], d['all_losses']), (0, 1, 1))
        # By hand: x = [T, F, T], y = [F, T, T] over spans (S0, S1, S1).
        # Omitting S0 keeps spans 2-3: x = 0 + 1 = 1, y = 1 + 1 = 2, so x - y = -1.
        # Omitting S1 keeps span 1:    x = 1,         y = 0,         so x - y = +1.
        self.assertEqual(d['all_omitting_system'], {'S0': -1, 'S1': 1})
        with self.assertRaises(ValueError):
            t2.count_table({'a': x['a']}, meta)




class IdenticalTests(unittest.TestCase):
    def test_catches_one_cell_and_a_changed_nan_mask(self):
        a = {'x': np.array([[0.1, np.nan], [0.3, 0.4]], np.float32)}
        self.assertEqual(t2.identical({'x': a['x'].copy()}, a), (True, 0.0))
        one = a['x'].copy()
        one[1, 1] = np.nextafter(np.float32(0.4), np.float32(1))
        ok, worst = t2.identical({'x': one}, a)
        self.assertFalse(ok)
        self.assertGreater(worst, 0)
        mask = a['x'].copy()
        mask[0, 1] = 0.2
        self.assertEqual(t2.identical({'x': mask}, a), (False, None))
        self.assertFalse(t2.identical({'x': a['x'][:1]}, a)[0])
        self.assertFalse(t2.identical({'y': a['x']}, a)[0])


def items(rng, shift=0.0):
    out = []
    for aid in ('a', 'b', 'held'):
        y = rng.integers(-1, 2, (6, 5))
        out.append({'aid': aid, 'X': (rng.random((6, 5, 3)) + shift).astype(np.float32), 'yP': y,
                    'valid': np.ones((6, 5), bool), 'shape': (6, 5)})
    return out


class HeldOutTests(unittest.TestCase):
    def test_held_area_cannot_change_training_matrix_or_normalisation(self):
        its = items(np.random.default_rng(1))
        pos = {it['aid']: i for i, it in enumerate(its)}
        extra = {it['aid']: np.random.default_rng(2).random((6, 5, 2)).astype(np.float32) for it in its}
        X, y = t2.training_matrix(its, pos, [0, 1, 2], ['a', 'b'], extra, 3)
        its[2] = {**its[2], 'X': its[2]['X'] * 100, 'yP': 1 - its[2]['yP']}
        extra['held'] = extra['held'] + 50
        X2, y2 = t2.training_matrix(its, pos, [0, 1, 2], ['a', 'b'], extra, 3)
        np.testing.assert_array_equal(X, X2)
        np.testing.assert_array_equal(y, y2)
        self.assertEqual(X.shape[1], 5)

        # Temporal arms: the held area's summaries do not enter the normalisation.
        raw = {'median': {a: np.random.default_rng(k).random((4, 6, 5)).astype(np.float32)
                          for k, a in enumerate(('a', 'b', 'held'))}}
        shapes = {a: (6, 5) for a in raw['median']}
        _, n1 = t2.arm_features('T1', raw, ['a', 'b'], ['a', 'b', 'held'], shapes)
        raw['median']['held'] = raw['median']['held'] * 1000
        _, n2 = t2.arm_features('T1', raw, ['a', 'b'], ['a', 'b', 'held'], shapes)
        self.assertEqual(n1, n2)

    def test_d2_fold_normalisation_ignores_the_held_area(self):
        scenes = {a: np.random.default_rng(k).random((4, 6, 5)) for k, a in enumerate(('a', 'b', 'held'))}

        def fake(entry):
            return scenes[entry['aoi_id']], np.ones((6, 5), bool), -1000
        by_id = {a: {'aoi_id': a} for a in scenes}
        with patch.object(t2.rr, 'reflectance', side_effect=fake):
            _, m1, s1 = t2.rr.fold_bundle(by_id, ['a', 'b', 'held'], ['a', 'b'])
            scenes['held'] = scenes['held'] + 7
            x, m2, s2 = t2.rr.fold_bundle(by_id, ['a', 'b', 'held'], ['a', 'b'])
        self.assertEqual((m1, s1), (m2, s2))
        self.assertGreater(float(x['held'].mean()), 5)


def tables(changes=()):
    base = {p: {t2.name(a, s): {'all': 10, 'primary_stop': 8} for a, s in t2.JOBS} for p in t2.PARTS}
    for p in t2.PARTS:
        base[p]['T1_s0'] = {'all': 30, 'primary_stop': 25}
    for (p, label), v in dict(changes).items():
        base[p][label] = {'all': v[0], 'primary_stop': v[1]}
    return base


class GateTests(unittest.TestCase):
    def test_seeds_1_to_4_and_t1_cloudy_cannot_change_the_gate(self):
        feasible = {a: True for a in t2.MAIN_ARMS}
        ref = t2.gate_decision(tables(), feasible, [])
        self.assertEqual(ref['advancing_arms'], ['T1'])
        for p in t2.PARTS:
            changes = {(p, 'T1-cloudy_s0'): (60, 60), (p, 'T1_s1'): (0, 0), (p, 'T2_s4'): (60, 60),
                       (p, 'A0_s2'): (60, 60), (p, 'D2-window_s3'): (60, 60)}
            self.assertEqual(t2.gate_decision(tables(changes), feasible, []), ref)
        self.assertEqual(t2.gate_decision(tables(), {**feasible, 'T1-cloudy': False}, []), ref)
        self.assertIsNone(t2.gate_decision(tables(), {**feasible, 'T2': False}, [])['advancing_arms'])
        withheld = t2.gate_decision(tables(), feasible, [{'partition': 'train', 'map': 'T2_s0'}])
        self.assertIsNone(withheld['advancing_arms'])
        self.assertTrue(withheld['status'].startswith('technical failure'))


class FakeScorer:
    """Synthetic stand-in for Scorer: one area per partition, fixed counts, optional trace disagreements.
    bad: the trace shortlists one span fewer. swapped: the trace swaps one hit and one miss, so totals agree."""

    def __init__(self, bad=(), swapped=()):
        self.parts = {'train': ['ta'], 'inner_val': ['ia']}
        n = {'train': 25, 'inner_val': 20}
        self.meta = {p: [{'area': self.parts[p][0], 'way': 1, 'pair': str(i), 'stratum': 'short', 'component': 1,
                          'system': 'S0'} for i in range(n[p])] for p in t2.PARTS}
        self.days = {p: [{'valid_days_full_a': 5, 'valid_days_partly_cloudy_a': 1}] * n[p] for p in t2.PARTS}
        self.digests = {}
        self.bad = set(bad)
        self.swapped = set(swapped)
        self.hits = {('A0_s0', 'train'): (21, 19), ('A0_s0', 'inner_val'): (15, 11), ('D2_s0', 'inner_val'): (14, 14)}

    def counts(self, label, p):
        return self.hits.get((label, p), (10, 8))

    def flags(self, label, p):
        n = len(self.meta[p])
        a, s = self.counts(label, p)
        d = {k: [i < s for i in range(n)] for k in t2.COUNT_KEYS}
        d['all'] = [i < a for i in range(n)]
        d.update({k: 1.0 for k in t2.SUM_KEYS}, empty_shortlist=False)
        return {self.parts[p][0]: d}

    def released_flags(self):
        return {'A0': {'ia': self.flags('A0_s0', 'inner_val')['ia']}, 'D2': {'ia': self.flags('D2_s0', 'inner_val')['ia']}}

    def trace(self, label, p):
        a, s = self.counts(label, p)
        if (label, p) in self.bad:
            s -= 1
        cand = [i < a for i in range(len(self.meta[p]))]
        short = [i < s for i in range(len(self.meta[p]))]
        if (label, p) in self.swapped:
            short[s - 1], short[s] = short[s], short[s - 1]      # same total, different spans
        rows = [{'partition': p, 'map': label, **mt, 'candidate': int(c), 'shortlisted': int(h)}
                for mt, c, h in zip(self.meta[p], cand, short)]
        return {'candidate': sum(cand), 'shortlisted': sum(short)}, rows

    def cell_ap(self, label, p):
        return {'mean': None, 'by_component': []}


class RunScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.marker, self.out = self.root / 'SCORED', self.root / 'out'
        self.labels = [(t2.name(a, s), p) for a, s in t2.JOBS for p in t2.PARTS]
        self.feasible = {a: True for a in t2.MAIN_ARMS}

    def tearDown(self):
        self.tmp.cleanup()

    def run_score(self, scorer):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                return t2.run_score(scorer, self.labels, self.feasible, self.marker, 'm', self.out, {}), buf.getvalue()
            except SystemExit as e:
                return e, buf.getvalue()

    def test_complete_run_prints_no_new_counts_before_saving(self):
        decision, printed = self.run_score(FakeScorer())
        self.assertEqual(decision['status'], 'complete')
        self.assertEqual(decision['advancing_arms'], [])
        lines = printed.splitlines()
        before = lines[:lines.index(f'saved {self.out}')]
        self.assertTrue(before[0].startswith('released counts reproduced'))
        self.assertEqual(sorted(before[1:]), sorted(f'scored {p} {l}' for l, p in self.labels
                                                    if (l, p) not in t2.RELEASED_MAPS))
        with (self.out / 'spans.csv').open() as fh:
            rows = list(t2.csv.DictReader(fh))
        self.assertEqual(len(rows), len(self.labels) * 45 // 2)
        self.assertEqual(rows[0]['valid_days_full_a'], '5')      # day counts saved beside the hit flags
        self.assertIn('primary_stop', rows[0])
        self.assertEqual(len(json.loads((self.out / 'score.json').read_text())['partitions']['train']['paired']), 15)

    def test_trace_disagreement_on_a_new_map_saves_outputs_and_withholds_the_gate(self):
        e, printed = self.run_score(FakeScorer(bad=[('T1_s0', 'inner_val')]))
        self.assertIsInstance(e, SystemExit)
        self.assertIn('Technical failure', str(e))
        rec = json.loads((self.out / 'score.json').read_text())
        self.assertTrue(rec['gate']['status'].startswith('technical failure'))
        self.assertIsNone(rec['gate']['advancing_arms'])
        self.assertEqual(rec['gate']['disagreements'], [{'partition': 'inner_val', 'map': 'T1_s0'}])
        self.assertTrue((self.out / 'spans.csv').is_file() and self.marker.is_file())
        self.assertNotIn('gate', printed)

    def test_released_map_disagreement_stops_before_the_marker(self):
        for bad in ([('D2_s0', 'inner_val')], [('A0_s0', 'train')]):
            e, _ = self.run_score(FakeScorer(bad=bad))
            self.assertIn('released map', str(e))
            self.assertFalse(self.marker.exists() or self.out.exists())
        scorer = FakeScorer()
        scorer.hits[('A0_s0', 'train')] = (21, 18)
        e, _ = self.run_score(scorer)
        self.assertIn('not reproduced', str(e))
        self.assertFalse(self.marker.exists() or self.out.exists())

    def test_swapped_flags_with_equal_totals_are_a_disagreement(self):
        # Released map: the run stops before the output directory and the marker.
        e, _ = self.run_score(FakeScorer(swapped=[('D2_s0', 'inner_val')]))
        self.assertIn('released map', str(e))
        self.assertFalse(self.marker.exists() or self.out.exists())
        # New map: outputs saved, technical failure, gate withheld.
        e, printed = self.run_score(FakeScorer(swapped=[('T2_s0', 'train')]))
        self.assertIn('Technical failure', str(e))
        rec = json.loads((self.out / 'score.json').read_text())
        self.assertEqual(rec['gate']['disagreements'], [{'partition': 'train', 'map': 'T2_s0'}])
        self.assertIsNone(rec['gate']['advancing_arms'])
        self.assertNotIn('gate', printed)

    def test_crash_after_scoring_leaves_raw_scores_and_marker_and_prints_no_new_counts(self):
        class Crash(FakeScorer):
            def cell_ap(self, label, p):
                raise RuntimeError('cell AP failed')

        class TraceCrash(FakeScorer):                 # the first new map traced: raw scores must already exist
            def trace(self, label, p):
                if (label, p) not in t2.RELEASED_MAPS:
                    raise RuntimeError('trace failed')
                return super().trace(label, p)
        for scorer, message in ((Crash(), 'cell AP failed'), (TraceCrash(), 'trace failed')):
            with self.subTest(message):
                for f in (self.marker, *(self.out.glob('*') if self.out.exists() else ())):
                    f.unlink(missing_ok=True)
                if self.out.exists():
                    self.out.rmdir()
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), self.assertRaisesRegex(RuntimeError, message):
                    t2.run_score(scorer, self.labels, self.feasible, self.marker, 'm', self.out, {})
                self.assertTrue(self.marker.is_file())
                self.assertFalse((self.out / 'score.json').exists())
                raw = json.loads((self.out / 'score_raw.json').read_text())['per_map']
                self.assertEqual(sorted((label, p) for p, d in raw.items() for label in d), sorted(self.labels))
                self.assertEqual(sum(raw['train']['T1_s0']['ta']['all']), 10)
                lines = buf.getvalue().splitlines()
                self.assertTrue(lines[0].startswith('released counts reproduced'))
                self.assertEqual(sorted(lines[1:]), sorted(f'scored {p} {l}' for l, p in self.labels
                                                           if (l, p) not in t2.RELEASED_MAPS))

    def test_score_json_records_the_raw_hash(self):
        self.run_score(FakeScorer())
        rec = json.loads((self.out / 'score.json').read_text())
        self.assertEqual(rec['outputs_sha256']['score_raw.json'], t2.sha(self.out / 'score_raw.json'))


class TraceAgreementTests(unittest.TestCase):
    def test_compares_span_by_span_not_totals(self):
        meta = [{'area': 'a', 'pair': '1-2'}, {'area': 'a', 'pair': '2-3'}, {'area': 'b', 'pair': '4-5'}]
        per = {'a': {'all': [True, False], 'primary_stop': [True, False]},
               'b': {'all': [True], 'primary_stop': [False]}}

        def rows(cand, short):
            return [{**m, 'candidate': c, 'shortlisted': s} for m, c, s in zip(meta, cand, short)]
        self.assertTrue(t2.trace_agrees(rows([1, 0, 1], [1, 0, 0]), per, meta))
        self.assertFalse(t2.trace_agrees(rows([0, 1, 1], [1, 0, 0]), per, meta))     # candidates swapped
        self.assertFalse(t2.trace_agrees(rows([1, 0, 1], [0, 1, 0]), per, meta))     # shortlist swapped
        self.assertFalse(t2.trace_agrees(rows([1, 0, 1], [0, 0, 1]), per, meta))     # across areas
        self.assertFalse(t2.trace_agrees(rows([1, 1, 0], [1, 0, 0])[::-1], per, meta))   # span order changed


class CodeHashTests(unittest.TestCase):
    def test_every_imported_subgrid_module_is_hashed(self):
        """Every subgrid module reachable from temporal_stage2 through any import, including imports inside
        functions, is in CODE."""
        import ast

        def imported(path):
            found = set()
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module == 'subgrid':
                    found |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('subgrid.'):
                    found.add(node.module.split('.')[1])
                elif isinstance(node, ast.Import):
                    found |= {a.name.split('.')[1] for a in node.names if a.name.startswith('subgrid.')}
            return found
        src = t2.ROOT / 'subgrid'
        seen, todo = set(), ['temporal_stage2']
        while todo:
            mod = todo.pop()
            if mod not in seen:
                seen.add(mod)
                todo += sorted(imported(src / f'{mod}.py'))
        self.assertEqual(sorted(t2.code_hashes()), sorted(f'subgrid/{m}.py' for m in seen))


class SecondScoreTests(unittest.TestCase):
    def test_second_run_refused_even_with_another_out(self):
        with TemporaryDirectory() as tmp:
            fits = Path(tmp) / 'fits'
            fits.mkdir()
            (fits / t2.MARKER).write_text('started earlier')
            feasible = {'feasible': {a: True for a in t2.MAIN_ARMS}}
            with patch.object(t2, 'check_protocol', return_value={}), \
                    patch.object(t2, 'check_features', return_value=feasible):
                for out in (Path(tmp) / 'score_a', Path(tmp) / 'score_b'):
                    with self.assertRaisesRegex(SystemExit, 'Already scored'):
                        t2.score(Path(tmp), Path(tmp), fits, out)
                    self.assertFalse(out.exists())


class ResumeTests(unittest.TestCase):
    def test_resume_requires_the_same_protocol_hash(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'fits'
            jobs = [('A0', 0)]
            with patch.dict(t2.os.environ, {'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}):
                rec = t2.open_record(out, 'p1', 'f1', jobs)
            self.assertEqual(rec['sessions'][0]['threads'], {'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'})
            with self.assertRaisesRegex(SystemExit, 'another protocol'):
                t2.open_record(out, 'p2', 'f1', jobs)
            with self.assertRaisesRegex(SystemExit, 'other features'):
                t2.open_record(out, 'p1', 'f2', jobs)
            with self.assertRaisesRegex(SystemExit, 'job list'):
                t2.open_record(out, 'p1', 'f1', [('A0', 0), ('T1', 0)])
            self.assertEqual(len(t2.open_record(out, 'p1', 'f1', jobs)['sessions']), 2)


class ProtocolTests(unittest.TestCase):
    def test_changed_code_hash_is_refused(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            code = t2.code_hashes()
            code['subgrid/temporal_stage2.py'] = '0' * 64
            t2.save(stage / 'protocol.json', {'code_sha256': code, 'pinned_sha256': t2.PINNED})
            with self.assertRaisesRegex(SystemExit, 'Source differs'):
                t2.check_protocol(stage)

    def test_changed_pinned_file_is_refused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'pinned.txt').write_text('archived')
            pinned = {'pinned.txt': t2.sha(root / 'pinned.txt')}
            t2.save(root / 'protocol.json', {'code_sha256': {'m': 'h'}, 'pinned_sha256': pinned})
            with patch.object(t2, 'ROOT', root), patch.object(t2, 'PINNED', pinned), \
                    patch.object(t2, 'code_hashes', return_value={'m': 'h'}):
                (root / 'pinned.txt').write_text('changed')
                with self.assertRaisesRegex(SystemExit, 'Pinned input changed'):
                    t2.check_protocol(root)
                with patch.object(t2, 'PINNED', {'pinned.txt': '1' * 64}):
                    with self.assertRaisesRegex(SystemExit, 'Pinned inputs differ'):
                        t2.check_protocol(root)


class DayCountTests(unittest.TestCase):
    def test_counts_at_supports_and_midpoint(self):
        counts = np.zeros((2, 3, 3), np.int16)
        counts[0] = np.arange(9).reshape(3, 3)
        counts[1] = 10 + np.arange(9).reshape(3, 3)
        T = [10.0, 0.0, 0.0, 0.0, -10.0, 30.0]                     # 3 x 3 cells of 10 m, origin (0, 30)
        spans = [{'a': [5.0, 25.0], 'b': [25.0, 5.0]}, {'a': [5.0, 25.0], 'b': [45.0, 25.0]}]
        rows = t2.span_day_counts(counts, spans, T, (3, 3))
        self.assertEqual(rows[0], {'valid_days_full_a': 0, 'valid_days_full_mid': 4, 'valid_days_full_b': 8,
                                   'valid_days_partly_cloudy_a': 10, 'valid_days_partly_cloudy_mid': 14,
                                   'valid_days_partly_cloudy_b': 18})
        self.assertIsNone(rows[1]['valid_days_full_b'])            # support off the grid
        self.assertEqual(rows[1]['valid_days_full_mid'], 2)


if __name__ == '__main__':
    unittest.main()
