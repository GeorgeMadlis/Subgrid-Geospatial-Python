import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from subgrid import jepa_compare as jc
from subgrid import shared_training as st


def labels(shape, pos, seed):
    rng = np.random.default_rng(seed)
    y = np.zeros(shape, np.int8)
    y[rng.random(shape) < pos] = 1
    y[rng.random(shape) < 0.05] = -1
    return y


def item(shape=(60, 80), pos=0.05, seed=0, cols=5):
    rng = np.random.default_rng(100 + seed)
    return {'yP': labels(shape, pos, seed), 'X': rng.random(shape + (cols,)).astype('float32'),
            'valid': np.ones(shape, bool), 'shape': shape}


def five(v):
    return [v] * 5


def good_d(su=0.2, sa=0.3, ua=0.1, single=0.2, omit=0.1):
    return {'S-U': five(su), 'S-A0': five(sa), 'U-A0': five(ua), 'S-U single': five(single),
            'omit': {k: five(omit) for k in ('a', 'b', 'c', 'd')}}


class SamplingTests(unittest.TestCase):
    def test_negative_shares(self):
        self.assertEqual(st.negatives(4), [12000] * 4)
        u = st.negatives(7)
        self.assertEqual(sum(u), 48000)
        self.assertEqual(u, [6858] + [6857] * 6)

    def test_arm_areas(self):
        self.assertEqual(st.arm_areas('A0'), ([], []))
        self.assertEqual(st.arm_areas('U')[1], st.negatives(7))
        areas, negs = st.arm_areas('S-fresh_v7_01')
        self.assertEqual(areas, ['fresh_v7_04', 'test_v5_02', 'test_v5_04'])
        self.assertEqual(negs, [12000] * 3)
        with self.assertRaises(SystemExit):
            st.arm_areas('S-dev_01')

    def test_draw_equals_sample_points_and_added_areas_leave_dev_rows_unchanged(self):
        dev = [item(seed=s) for s in range(3)]
        ref = jc.sample_points(dev, range(3), max_neg=500, seed=7)
        rng = np.random.default_rng(7)
        mine = [st.draw(d['yP'], 500, rng) for d in dev]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(mine, ref)))
        with mock.patch.object(st, 'DEV_NEG', 500):
            added = item(shape=(100, 100), seed=9)
            src = [st.dev_source(d) for d in dev] + [((lambda: ((lambda p: added['X'][p[:, 0], p[:, 1]]),
                                                                added['yP'])), 123)]
            X, y, cells = st.matrix(src, 7)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(cells[:3], ref)))
        self.assertEqual(int((y[-len(cells[3]):] == 0).sum()), 123)
        self.assertEqual(int((y[-len(cells[3]):] == 1).sum()), int((added['yP'] == 1).sum()))
        self.assertEqual(X.shape, (len(y), 5))

    def test_added_source_reads_split_features_like_the_concatenated_array(self):
        it = item(shape=(30, 40), seed=4, cols=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fresh_hv_99.npz'
            np.savez(path, X3=it['X'][..., :3], X4=it['X'][..., 3:], yP=it['yP'])
            with mock.patch.object(st, 'cache_path', lambda aid: path):
                get, m = st.added_source('fresh_hv_99', 50)
                rows, y = get()
        pts = st.draw(y, m, np.random.default_rng(0))
        self.assertTrue(np.array_equal(rows(pts), it['X'][pts[:, 0], pts[:, 1]]))

    def test_fit_refuses_to_predict_an_added_area(self):
        items = {'dev_01': item(), 'fresh_v7_01': item()}
        with self.assertRaises(SystemExit):
            st.fit_arm(items, ['dev_01'], 'S', 0, ['fresh_v7_01'])
        with self.assertRaises(SystemExit):
            st.fit_arm(items, ['dev_01'], 'S', 0, ['dev_99'])


class SelectionTests(unittest.TestCase):
    def test_closest_subset_ties(self):
        self.assertEqual(st.closest_subset({'a': 5, 'b': 5, 'c': 10}, 10), ['c'])          # fewer areas
        self.assertEqual(st.closest_subset({'b': 4, 'a': 4, 'c': 6}, 4), ['a'])            # first sorted
        self.assertEqual(st.closest_subset({'a': 3, 'b': 4, 'c': 9}, 12), ['a', 'c'])

    def test_select_arms(self):
        counts = {'s1': (40, 12, 1, 100), 's2': (30, 10, 1, 50), 'x': (20, 3, 1, 70), 'y': (10, 1, 1, 10),
                  'u1': (20, 0, 1, 90), 'u2': (20, 0, 1, 60), 'u3': (20, 0, 1, 40)}
        s, u, neither = st.select_arms(counts)
        self.assertEqual(s, ['s1', 's2'])
        self.assertEqual(u, ['u1', 'u2'])
        self.assertEqual(neither, ['u3', 'x', 'y'])

    def test_protocol_arms_follow_from_the_drafting_counts(self):
        s, u, neither = st.select_arms(st.EXPECT)
        self.assertEqual((s, u), (st.ARMS_EXPECTED['S'], st.ARMS_EXPECTED['U']))
        self.assertEqual(sum(st.EXPECT[a][3] for a in s), 28279)
        self.assertEqual(sum(st.EXPECT[a][3] for a in u), 28341)
        self.assertIn('fresh_hv_06', neither)
        self.assertIn('fresh_v7_06', neither)


class MeasureTests(unittest.TestCase):
    def test_disc_peaks_and_offset(self):
        t = [10.0, 0.0, 0.0, 0.0, -10.0, 1000.0]
        p = np.zeros((100, 100))
        p[50, 20:80] = 0.8                       # a line along row 50, y = 1000 - 505 = 495
        p[20, 20:80] = 0.3                       # a weaker line 300 m north, y = 795
        xy = st.rr.cell_centres(p.shape, t)
        a, b = [255.0, 495.0], [705.0, 495.0]
        self.assertEqual(st.disc_peaks(p, xy, a, b).tolist(), [0.8, 0.8, 0.8])
        moved = st.disc_peaks(p, xy, a, b, 300.0)
        other = st.disc_peaks(p, xy, a, b, -300.0)
        self.assertEqual(sorted([moved.tolist()[0], other.tolist()[0]]), [0.0, 0.3])

    def test_weakest_and_seed_median(self):
        self.assertEqual(st.weakest([0.5, 0.2, 0.9]), 0.2)
        self.assertIsNone(st.weakest([0.5, None, 0.9]))
        med, n = st.seed_median({'a': 0.5, 'b': 0.4, 'c': None}, {'a': 0.1, 'b': 0.3, 'c': 0.2}, ['a', 'b', 'c'])
        self.assertAlmostEqual(med, 0.25)
        self.assertEqual(n, 2)
        self.assertEqual(st.seed_median({}, {}, ['a']), (None, 0))


class ReadingTests(unittest.TestCase):
    def test_reading_1_and_qualifier(self):
        r = st.reading(good_d(single=0.2))
        self.assertEqual((r['reading'], r['qualifier']), (1, 'general'))
        r = st.reading(good_d(single=0.15))
        self.assertEqual((r['reading'], r['qualifier']), (1, 'specific to the setting'))

    def test_each_reading_1_condition_fails_alone(self):
        base = good_d()
        cases = {'S-U': dict(base, **{'S-U': five(0.09)}),
                 'S-U seeds': dict(base, **{'S-U': [0.5, 0.5, 0.0, 0.0, 0.0]}),
                 'omit': dict(base, omit=dict(base['omit'], c=five(0.04))),
                 'S-A0': dict(base, **{'S-A0': five(0.09)})}
        for name, d in cases.items():
            r = st.reading(d)
            self.assertNotEqual(r['reading'], 1, name)
            self.assertFalse(r['conditions']['1'][name], name)
            self.assertEqual(sum(not v for v in r['conditions']['1'].values()), 1, name)

    def test_reading_2_3_4(self):
        self.assertEqual(st.reading(good_d(su=0.02, sa=0.15, ua=0.13))['reading'], 2)
        self.assertEqual(st.reading(good_d(su=0.02, sa=0.15, ua=0.09))['reading'], 4)       # amount too small
        self.assertEqual(st.reading(good_d(su=0.02, sa=0.04, ua=0.02))['reading'], 3)
        self.assertEqual(st.reading(good_d(su=0.07, sa=0.12, ua=0.05))['reading'], 4)
        d = good_d()
        d['S-U'] = [0.3, 0.3, 0.3, 0.3, None]
        self.assertNotEqual(st.reading(d)['reading'], 1)

    def test_recommend(self):
        g1 = {'A0': five(10), 'S': five(13), 'U': five(11)}
        inner = {'A0': five(10), 'S': five(10), 'U': five(10)}
        off = {'A0': 10.0, 'S': 12.5, 'U': 11.0}
        r = st.recommend(1, g1, inner, off)
        self.assertTrue(r['met'])
        self.assertEqual(r['recommended'], 'S')
        for change in ({'g1': dict(g1, S=five(11))}, {'g1': dict(g1, U=five(13))},
                       {'inner': dict(inner, S=five(9))}, {'off': dict(off, S=12.6)}):
            args = {'g1': g1, 'inner': inner, 'off': off, **change}
            self.assertFalse(st.recommend(1, args['g1'], args['inner'], args['off'])['met'], change)
        r = st.recommend(2, g1, inner, off)
        self.assertFalse(r['met'])                      # U is only +5 above A0
        r = st.recommend(2, dict(g1, U=five(12)), inner, off)
        self.assertEqual((r['met'], r['recommended']), (True, 'S and U together'))
        self.assertFalse(st.recommend(3, g1, inner, off)['met'])
        self.assertFalse(st.recommend(4, g1, inner, off)['met'])


class SummaryTests(unittest.TestCase):
    def test_summarise_end_to_end(self):
        rng = np.random.default_rng(1)
        spans = [{'key': f'dev_01:{i}', 'area': 'dev_01', 'corridor': 'shared' if i < 12 else 'single',
                  'never_found': i % 2 == 0} for i in range(16)]
        copies = [{'id': f'c{i}', 'area': 'dev_01'} for i in range(25)]
        lift = {'A0': 0.0, 'U': 0.05, 'S': 0.3}
        arms = ['A0', 'S', 'U'] + [f'S-{k}' for k in st.ARMS_EXPECTED['S']]
        raw = {'g1': {}, 'inner': {}}
        for s in st.SEEDS:
            for arm in arms:
                up = lift.get(arm, 0.25)
                raw['g1'][f'{arm}/s{s}'] = {
                    'span_disc': {x['key']: [0.2 + up + 0.01 * s] * 3 for x in spans},
                    'copy_disc': {c['id']: [float(v)] * 3 for c, v in zip(copies, rng.random(25) * 0.2)},
                    'flags': {x['key']: {'all': 1, 'primary_stop': int(arm != 'A0' or j < 4)} for j, x in enumerate(spans)},
                    'totals': {'dev_01': {'off_power_km': 1.0, 'bridges': 2, 'bridge_km': 0.1}}}
                if arm in ('A0', 'S', 'U'):
                    raw['inner'][f'{arm}/s{s}'] = {'flags': {'dev_08:1': {'all': 1, 'primary_stop': 1}},
                                                   'totals': {}}
        out = st.summarise(raw, spans, copies)
        self.assertEqual(out['reading']['reading'], 1)
        self.assertAlmostEqual(out['reading']['D']['S-U'], 0.25)
        self.assertEqual(out['g1_shortlisted']['A0'], five(4))
        self.assertEqual(out['g1_shortlisted']['S'], five(16))
        self.assertTrue(out['recommendation']['checks']['S']['g1_vs_A0'])
        self.assertFalse(out['recommendation']['checks']['S']['g1_vs_U'])
        self.assertFalse(out['recommendation']['met'])
        self.assertEqual(out['weakest_shares']['S/s0/shared'], {'ge_0.4': 12, 'ge_0.6': 0, 'spans': 12})
        self.assertEqual(out['q2_auc']['S/s0/all'], 1.0)


class JobTests(unittest.TestCase):
    def test_forty_fits(self):
        j = st.jobs()
        self.assertEqual(len(j), 40)
        self.assertEqual(sum(f == 'fold_0' for f, _, _ in j), 30)
        self.assertEqual({a for f, a, _ in j if f == 'final'}, {'S', 'U'})


if __name__ == '__main__':
    unittest.main()
