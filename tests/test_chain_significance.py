import unittest

import numpy as np
from shapely.geometry import LineString

from subgrid import chain_significance as cs
from subgrid import jepa_compare as jc
from subgrid import linear_v4 as v4

T = np.array([10.0, 0.0, 0.0, 0.0, -10.0, 2000.0])     # 10 m cells; row r has y = 2000 - 10 (r + 0.5)
ROW = 100
Y = 2000 - 10 * (ROW + 0.5)


def x_of(col):
    return 10 * (col + 0.5)


def background(shape=(200, 300), share=0.05, seed=3):
    """Low map with 5% isolated high cells away from the test line, so q_tau is about 0.05."""
    rng = np.random.default_rng(seed)
    p = np.full(shape, 0.05, 'float32')
    hot = rng.random(shape) < share
    hot[ROW - 8:ROW + 9] = False
    p[hot] = 0.95
    return p


def ridge(p, cols, value=0.9):
    for c in cols:
        p[ROW, c] = value
    return p


def segs_for(pieces):
    return [{'geom': g, 'width_m': 10.0} for g in pieces]


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((200, 300), bool)

    def test_chain_of_short_pieces_on_one_line_passes_but_pieces_fail(self):
        p = background()
        cols = [c for c in range(20, 280) if (c - 20) % 5 < 3]        # 30 m pieces, 20 m gaps
        ridge(p, cols)
        p0, q, n = cs.null_model(p, self.valid)
        pieces = [LineString([(x_of(c), Y), (x_of(c + 2), Y)]) for c in range(20, 278, 5)]
        chain = LineString([(x_of(20), Y), (x_of(277), Y)])
        nfa, k = cs.chain_nfa(chain, segs_for(pieces), list(range(len(pieces))), p0, T, q, n)
        self.assertLess(nfa, 0.0)
        for g in pieces[:5]:
            self.assertGreaterEqual(v4.nfa_log10(g, p0, T, q, n, 5.0)[0], 0.0)

    def test_scattered_pieces_with_long_gaps_fail(self):
        p = background()
        cols = [c for start in (20, 140, 260) for c in range(start, start + 3)]
        ridge(p, cols)
        p0, q, n = cs.null_model(p, self.valid)
        pieces = [LineString([(x_of(s), Y), (x_of(s + 2), Y)]) for s in (20, 140, 260)]
        chain = LineString([(x_of(20), Y), (x_of(262), Y)])
        self.assertGreaterEqual(cs.chain_nfa(chain, segs_for(pieces), [0, 1, 2], p0, T, q, n)[0], 0.0)

    def test_bridge_samples_count_as_failures_where_the_map_is_low(self):
        chain = LineString([(x_of(20), Y), (x_of(277), Y)])
        pieces = [LineString([(x_of(20), Y), (x_of(120), Y)]), LineString([(x_of(180), Y), (x_of(277), Y)])]
        low = ridge(background(), list(range(20, 121)) + list(range(180, 278)))
        high = ridge(low.copy(), range(121, 180))
        results = []
        for p in (low, high):
            p0, q, n = cs.null_model(p, self.valid)
            results.append(cs.chain_nfa(chain, segs_for(pieces), [0, 1], p0, T, q, n))
        (nfa_low, n_low), (nfa_high, n_high) = results
        self.assertEqual(n_low, n_high)
        self.assertGreater(nfa_low, nfa_high)

    def test_weighted_median(self):
        self.assertEqual(cs.weighted_median([10, 30, 20], [1, 1, 1]), 20)
        self.assertEqual(cs.weighted_median([10, 100], [9, 1]), 10)
        self.assertEqual(cs.weighted_median([10, 100], [1, 9]), 100)


class GateTests(unittest.TestCase):
    def args(self, train=(3, 3, 2, 2, 1), inner=(2, 1, 1, 1, 0), omit=1, off=(10.0, 12.0)):
        systems = {'train': {'a': omit, 'b': 5}, 'inner_val': {'c': omit, 'd': 4}}
        comps = {'train': {'1': 5}, 'inner_val': {'5': omit, '6': 4}}
        return {'train': list(train), 'inner_val': list(inner)}, systems, comps, off

    def test_met(self):
        self.assertTrue(cs.gate(*self.args())['met'])

    def test_sum_below_threshold(self):
        self.assertFalse(cs.gate(*self.args(train=(2, 2, 2, 2, 1)))['met'])

    def test_too_few_positive_seeds(self):
        self.assertFalse(cs.gate(*self.args(inner=(5, 1, 0, 0, 0)))['met'])

    def test_omission_must_stay_positive(self):
        self.assertFalse(cs.gate(*self.args(omit=0))['met'])

    def test_off_power_cap(self):
        self.assertFalse(cs.gate(*self.args(off=(10.0, 12.6)))['met'])


class ScoreTests(unittest.TestCase):
    def test_arm_b_scoring_equals_score_map(self):
        rng = np.random.default_rng(7)
        p = (rng.random((120, 200)) * 0.3).astype('float32')
        p[59:62, 10:95] = 0.9
        p[59:62, 105:190] = 0.9
        valid = np.ones(p.shape, bool)
        t = np.array([10.0, 0.0, 500000.0, 0.0, -10.0, 6500000.0])
        y = 6500000 - 10 * 60.5
        item = {'valid': valid, 'transform': t, 'maps': {'MOSS_max': np.full(p.shape, 0.1, 'float32')}}
        spans = [{'a': [500000 + 10 * 20.5, y], 'b': [500000 + 10 * 180.5, y]}]
        power = LineString([(500000 + 205, y), (500000 + 1805, y)])
        search = {'gap_factor': 3, 'span_m': 278.85375291535155, 'tolerance_m': 40.0,
                  'sensitivity_tolerance_m': 60.0, 'budget_km_per_km2': 0.5572380834475096,
                  'historical_budget_km_per_km2': 0.5572380834475096,
                  'sensitivity_budget_km_per_km2': 0.30485102280199244}
        km2 = float(valid.sum()) * 100 / 1e6
        ref = jc.score_map(item, p, spans, power, power, km2, search)
        pieces, linked = cs.arm_paths('B', p, valid, t, search)
        mine, _ = cs.score_paths(item, pieces, linked, spans, power, power, km2, search)
        self.assertEqual(mine, ref)
        self.assertTrue(ref['all'][0])


if __name__ == '__main__':
    unittest.main()


class StageOneTests(unittest.TestCase):
    """Exercise the screen's code paths on synthetic data, since Stage 1 runs only once."""

    def test_arm_c_scores_and_tables(self):
        rng = np.random.default_rng(11)
        p = (rng.random((120, 200)) * 0.3).astype('float32')
        for c0 in range(10, 190, 12):                       # short pieces along one line
            p[59:62, c0:c0 + 6] = 0.9
        valid = np.ones(p.shape, bool)
        t = np.array([10.0, 0.0, 500000.0, 0.0, -10.0, 6500000.0])
        y = 6500000 - 10 * 60.5
        item = {'valid': valid, 'transform': t, 'maps': {'MOSS_max': np.full(p.shape, 0.1, 'float32')}}
        spans = [{'a': [500000 + 10 * 20.5, y], 'b': [500000 + 10 * 180.5, y]}]
        power = LineString([(500000 + 205, y), (500000 + 1805, y)])
        search = {'gap_factor': 3, 'span_m': 278.85375291535155, 'tolerance_m': 40.0,
                  'sensitivity_tolerance_m': 60.0, 'budget_km_per_km2': 0.5572380834475096,
                  'historical_budget_km_per_km2': 0.5572380834475096}
        pieces, linked = cs.arm_paths('C', p, valid, t, search)
        self.assertTrue(linked and all('chain_nfa_log10' in m for _, m in linked))
        for eps in (cs.EPS,) + cs.EPS_SENSITIVITY:
            kept = cs.keep(linked, eps)
            res, extra = cs.score_paths(item, pieces, kept, spans, power, None, 2.4, search)
            table = cs.path_table(kept, pieces, extra, power, 40.0, None)
            self.assertEqual(len(table), len(kept))
            self.assertEqual(len(res['primary_stop']), 1)

    def test_summarise(self):
        released, flags, tables, totals = {}, [], [], []
        for part, system, comp in (('train', 'S1', '1'), ('inner_val', 'S0', '5')):
            for k in range(3):
                pair = f'{k}-{k + 1}'
                released['A0_s0', part, 'a', pair] = {'system': system, 'component': comp}
                for s in cs.SEEDS:
                    for arm, hit in (('B', k == 0), ('C@0', k < 2), ('C@-2', k == 0), ('C@-4', False)):
                        flags.append({'map': f'A0_s{s}', 'partition': part, 'area': 'a', 'pair': pair, 'arm': arm,
                                      'all': int(hit), 'primary_stop': int(hit), 'primary_stop_60m': int(hit),
                                      'primary_stop_unbridged': int(hit)})
        for arm in ('B', 'C@0', 'C@-2', 'C@-4'):
            totals.append({'arm': arm, 'off_power_km': 1.0})
            tables.append({'arm': arm, 'shortlisted': True, 'reference': 'road', 'length_m': 500.0,
                           'bridges': 1, 'bridge_m': 50.0})
        out = cs.summarise(flags, tables, totals, released, ['a:1-2'], ['a:1-2'])
        self.assertEqual(out['per_seed_difference'], {'train': [1] * 5, 'inner_val': [1] * 5})
        self.assertFalse(out['gate']['met'])                 # train sum 5 < 10
        self.assertEqual(out['descriptive_recovery_seed0']['C@0']['strong_never_found_26'], 1)
        self.assertEqual(out['shortlist_km_by_reference']['B'], {'road': 0.5})
