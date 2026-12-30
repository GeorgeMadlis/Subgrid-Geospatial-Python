import unittest

import shapely
from shapely.geometry import LineString, box

from subgrid import ranking_new_areas as rn


def line(i, kv, coords, name=''):
    return {'id': i, 'kv': kv, 'name': name, 'geom': LineString(coords)}


def wc(tree=0.5, water=0.0, valid=1.0):
    return {'tree_fraction': tree, 'water_fraction': water, 'valid_fraction': valid}


class ExclusionTests(unittest.TestCase):
    def setUp(self):
        self.lines = [
            line(1, 110, [(0, 0), (5000, 0)], 'Alpha - Beta'),          # crosses the fit area
            line(2, 110, [(50000, 0), (60000, 0)], 'Alpha-Beta'),       # same name, far away
            line(3, 110, [(5000, 0), (5000, 30000)]),                   # shares an end node with line 1
            line(4, 110, [(90000, 0), (99000, 0)], 'Gamma'),            # unrelated
            line(5, 35, [(90000, 100), (99000, 100)], 'Alpha - Beta'),  # same name, but below 110 kV
        ]
        self.tree = shapely.STRtree([x['geom'] for x in self.lines])
        self.fit = rn.LineIndex(self.lines, self.tree, [box(-1000, -1000, 1000, 1000)])

    def test_reasons(self):
        self.assertEqual(self.fit.match(self.lines[0]), 'way_id')
        self.assertEqual(self.fit.match(self.lines[1]), 'name')
        self.assertEqual(self.fit.match(self.lines[2]), 'end_node')
        self.assertIsNone(self.fit.match(self.lines[3]))

    def test_window_exclusion_ignores_lines_below_110_kV(self):
        self.assertEqual(rn.excluded(box(52000, -5000, 58000, 5000), self.lines, self.tree, self.fit), ('name', 2))
        self.assertIsNone(rn.excluded(box(88000, -5000, 100000, 5000), self.lines, self.tree, self.fit))

    def test_no_fit_lines(self):
        empty = rn.LineIndex(self.lines, self.tree, [box(200000, 200000, 201000, 201000)])
        self.assertIsNone(empty.match(self.lines[0]))


class GreedyTests(unittest.TestCase):
    def test_spacing_worldcover_and_cap(self):
        cands = [{'bounds': [x, 0, x + 10000, 10000]} for x in (0, 15000, 30000, 45000, 60000, 75000)]
        stats = {0: wc(), 15000: wc(), 30000: wc(tree=0.9), 45000: None, 60000: wc(), 75000: wc()}
        chosen, checked = rn.greedy(cands, lambda b: stats[b[0]], n=2)
        self.assertEqual([c['bounds'][0] for c in chosen], [0, 30000 + 30000])   # 15 km is too close; 30 km fails WC
        self.assertEqual(checked, 4)
        chosen, _ = rn.greedy(cands, lambda b: stats[b[0]], n=10)
        self.assertEqual([c['bounds'][0] for c in chosen], [0, 60000])

    def test_worldcover_rule(self):
        self.assertTrue(rn.wc_ok(wc()))
        self.assertFalse(rn.wc_ok(wc(tree=0.2)))
        self.assertFalse(rn.wc_ok(wc(water=0.1)))
        self.assertFalse(rn.wc_ok(wc(valid=0.98)))


class Stage1Tests(unittest.TestCase):
    def test_drop_rule(self):
        e = {'aoi_id': 'new_01'}
        spans = [{'way': 1, 'stratum': 'long'}, {'way': 1, 'stratum': 'long'}, {'way': 2, 'stratum': 'short'}]
        ok = rn.area_check(e, 0.99, 0.99, spans, {'complete': True}, {'positive_px': 5})
        self.assertFalse(ok['dropped'])
        self.assertEqual((ok['eligible_spans'], ok['eligible_long'], ok['eligible_short'], ok['eligible_ways']),
                         (3, 2, 1, 2))
        bad = rn.area_check(e, 0.97, 0.99, [], {'complete': False}, None)
        self.assertTrue(bad['dropped'])
        self.assertEqual(len(bad['drop_reasons']), 3)
        self.assertEqual(rn.area_check(e, None, 0.9, [], None, {'x': 1})['drop_reasons'][0], 'no feature cache')

    def test_registry_grid(self):
        r = rn.registry_entry({'aoi_id': 'new_01', 'bounds': [500000.5, 6400000.0, 510000.5, 6410000.0]})
        self.assertEqual(r['shape'], [1000, 1000])
        self.assertEqual(r['transform'], [10.0, 0.0, 500000.5, 0.0, -10.0, 6410000.0])


class BorderTests(unittest.TestCase):
    def test_inside_fraction(self):
        country = box(0, 0, 10000, 10000)
        self.assertEqual(rn.inside_fraction([0, 0, 10000, 10000], country), 1.0)
        self.assertEqual(rn.inside_fraction([5000, 0, 15000, 10000], country), 0.5)
        self.assertEqual(rn.inside_fraction([20000, 0, 30000, 10000], country), 0.0)

    def test_replaced_cohort(self):
        first = [{'aoi_id': f'new_0{i}', 'bounds': [i, 0, i + 1, 1]} for i in range(1, 5)]
        sel = [{'window_id': 'new_01', 'bounds': [3, 0, 4, 1]}, {'window_id': 'new_02', 'bounds': [4, 0, 5, 1]},
               {'window_id': 'new_03', 'bounds': [9, 0, 10, 1]}, {'window_id': 'new_04', 'bounds': [8, 0, 9, 1]}]
        aois, dropped, added = rn.replaced_cohort(first, sel)
        self.assertEqual([e['aoi_id'] for e in aois], ['new_03', 'new_04', 'new_09', 'new_10'])
        self.assertEqual([e['aoi_id'] for e in dropped], ['new_01', 'new_02'])
        self.assertEqual([e['replaces_window_id'] for e in added], ['new_03', 'new_04'])


class Stage2Tests(unittest.TestCase):
    def test_finite_matches_valid(self):
        import numpy as np
        valid = np.array([[True, False], [True, True]])
        p = np.array([[0.1, np.nan], [0.2, 0.3]], dtype='float32')
        self.assertTrue(rn.finite_matches_valid(p, valid))
        p[1, 1] = np.nan
        self.assertFalse(rn.finite_matches_valid(p, valid))


if __name__ == '__main__':
    unittest.main()
