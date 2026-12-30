import unittest

import numpy as np
from shapely.geometry import LineString

from subgrid import budget_ranking as br
from subgrid import jepa_compare as jc

T = np.array([10.0, 0.0, 0.0, 0.0, -10.0, 3000.0])      # 10 m cells; row r has y = 3000 - 10 (r + 0.5)
SHAPE = (300, 300)
SEARCH = {'tolerance_m': 40.0, 'sensitivity_tolerance_m': 60.0}


def y_of(row):
    return 3000 - 10 * (row + 0.5)


def item():
    return {'valid': np.ones(SHAPE, bool), 'transform': T, 'maps': {'MOSS_max': np.zeros(SHAPE, 'float32')}}


def line(row, x0, x1):
    return LineString([(x0, y_of(row)), (x1, y_of(row))])


def paint(p, row, x0, x1, v):
    p[row, int(x0 // 10):int(x1 // 10)] = v


def span(row, x0, x1):
    return {'a': [x0 + 20, y_of(row)], 'b': [x1 - 20, y_of(row)]}


def search(budget_km):
    km2 = SHAPE[0] * SHAPE[1] * 100 / 1e6
    return dict(SEARCH, budget_km_per_km2=budget_km / km2), km2


class RankingTests(unittest.TestCase):
    def test_long_weak_path_loses_to_short_strong_one_under_E_only(self):
        p = np.full(SHAPE, 0.05, 'float32')
        paint(p, 50, 100, 1600, 0.3)                     # long, weak: 1,500 m at 0.3
        paint(p, 150, 100, 700, 0.9)                     # short, strong: 600 m at 0.9
        pieces = [line(50, 100, 1600), line(150, 100, 700)]
        linked = [(pieces[0], {'fragments': [0]}), (pieces[1], {'fragments': [1]})]
        s, km2 = search(1.6)
        res, table = br.score_map(item(), p, pieces, linked, [span(150, 100, 700)], None, km2, s)
        self.assertEqual(res['F']['primary'], [False])   # the long path is taken, then the list stops
        self.assertEqual(res['F-skip']['primary'], [False])
        self.assertEqual(res['E']['primary'], [True])
        self.assertEqual(res['E']['all'], res['F']['all'])
        self.assertAlmostEqual(table[0]['mean_value'], 0.3, places=5)
        self.assertAlmostEqual(table[1]['observed_m'], 600.0)

    def test_bridged_length_does_not_raise_E(self):
        rows = [{'length': 1000.0, 'observed_m': 400.0, 'mean_value': 0.8, 'road_median': 0.0},
                {'length': 400.0, 'observed_m': 400.0, 'mean_value': 0.8, 'road_median': 0.0}]
        f, e = br.scores(rows, 'length'), br.scores(rows, 'evidence')
        self.assertGreater(f[0], f[1])
        self.assertEqual(e[0], e[1])
        self.assertEqual(br.order_of(e), [0, 1])         # ties keep path order

    def test_skip_admits_a_shorter_path_and_stop_does_not(self):
        rows = [{'length': 500.0}, {'length': 800.0}, {'length': 300.0}]
        self.assertEqual(jc.shortlist([0, 1, 2], rows, 1000.0, skip=False).tolist(), [True, False, False])
        self.assertEqual(jc.shortlist([0, 1, 2], rows, 1000.0, skip=True).tolist(), [True, False, True])

    def test_density_ranks_a_short_bright_fragment_first(self):
        rows = [{'length': 2000.0, 'observed_m': 2000.0, 'mean_value': 0.7, 'road_median': 0.0},
                {'length': 30.0, 'observed_m': 30.0, 'mean_value': 0.95, 'road_median': 0.0}]
        self.assertEqual(br.order_of(br.scores(rows, 'density')), [1, 0])
        self.assertEqual(br.order_of(br.scores(rows, 'evidence')), [0, 1])

    def test_road_probability_discounts_every_score(self):
        rows = [{'length': 100.0, 'observed_m': 100.0, 'mean_value': 0.5, 'road_median': 1.0}]
        for kind in ('length', 'evidence', 'density'):
            self.assertEqual(br.scores(rows, kind), [0.0])

    def test_mean_value_ignores_missing_cells(self):
        p = np.full(SHAPE, np.nan, 'float32')
        paint(p, 50, 100, 300, 0.6)
        self.assertAlmostEqual(br.mean_value(p, T, [line(50, 100, 500)]), 0.6, places=5)
        self.assertEqual(br.mean_value(p, T, [line(200, 100, 500)]), 0.0)


def good(**change):
    args = {'m1': {'train': 0, 'inner_val': 1}, 'families': {'C': 10, 'S': 5, 'U': 6},
            'per_seed': [5, 4, 3, 0, 9], 'omit': {'train/S1': 8, 'inner_val/5': 3}, 'off': (10.0, 11.0)}
    args.update(change)
    return br.gate(**args)


class GateTests(unittest.TestCase):
    def test_met(self):
        r = good()
        self.assertTrue(r['met'])
        self.assertEqual(r['pooled'], 21)

    def test_each_condition_fails_alone(self):
        cases = {'m1_train': {'m1': {'train': -1, 'inner_val': 1}},
                 'm1_inner': {'m1': {'train': 0, 'inner_val': -1}},
                 'pooled': {'families': {'C': 9, 'S': 5, 'U': 5}},
                 'each_family': {'families': {'C': 25, 'S': 0, 'U': 6}},
                 'seeds': {'per_seed': [5, 4, 3, 0, -9]},
                 'omit': {'omit': {'train/S1': 8, 'inner_val/5': 0}},
                 'off_power': {'off': (10.0, 11.01)}}
        for name, change in cases.items():
            r = good(**change)
            self.assertFalse(r['met'], name)
            self.assertEqual([k for k, v in r['conditions'].items() if not v], [name])


class SummaryTests(unittest.TestCase):
    def test_summarise_end_to_end(self):
        released = {('A0_s0', 'train', 'dev_01', 'p1'): {'system': 'S1', 'component': '1'},
                    ('A0_s0', 'train', 'dev_02', 'p2'): {'system': 'S2', 'component': '2'},
                    ('A0_s0', 'inner_val', 'dev_08', 'p3'): {'system': 'S1', 'component': '6'}}
        flags, totals = [], []
        for n in br.SEEDS:
            for set_, fam, lab, part, aid, pair in (
                    ('M1', 'A0', f'A0_s{n}', 'train', 'dev_02', 'p2'),
                    ('M1', 'A0', f'A0_s{n}', 'inner_val', 'dev_08', 'p3'),
                    ('M2', 'C', f'A0_s{n}', 'train', 'dev_02', 'p2'),
                    ('M2', 'C', f'A0_s{n}', 'inner_val', 'dev_08', 'p3'),
                    ('M3', 'S', f'S_s{n}', 'train', 'dev_01', 'p1'),
                    ('M3', 'U', f'U_s{n}', 'train', 'dev_01', 'p1'),
                    ('M3', 'S', f'S_s{n}', 'inner_val', 'dev_08', 'p3')):
                for arm in br.ARMS:
                    hit = int(arm == 'E' and set_ != 'M1') or int(set_ == 'M1')
                    flags.append({'set': set_, 'family': fam, 'map': lab, 'partition': part, 'area': aid,
                                  'pair': pair, 'arm': arm, 'all': 1, 'primary': hit, 'primary_60m': hit,
                                  'primary_unbridged': hit})
                    totals.append({'set': set_, 'family': fam, 'map': lab, 'partition': part, 'area': aid,
                                   'arm': arm, 'used_km': 1.0, 'allowed_km': 2.9, 'off_power_km': 0.5,
                                   'bridges': 0, 'bridge_km': 0.0, 'shortlisted_paths': 1, 'paths': 3,
                                   'over_budget_paths': 0, 'empty': False})
        out = br.summarise(flags, totals, [], released)
        g = out['gate']
        self.assertEqual(g['m1'], {'train': 0, 'inner_val': 0})
        self.assertEqual(g['families'], {'C': 10, 'S': 10, 'U': 5})
        self.assertEqual(g['per_seed'], [5] * 5)
        self.assertEqual(out['omit']['train/S2'], 20)     # the two M2 training rows go
        self.assertEqual(out['omit']['train/S1'], 15)     # the M3 G1 rows go
        self.assertEqual(out['omit']['inner_val/6'], 15)  # every inner row goes
        self.assertTrue(g['met'])
        self.assertEqual(out['spans_by_arm']['M3/S/train']['E']['primary'], [1] * 5)


if __name__ == '__main__':
    unittest.main()
