import unittest

import numpy as np
from shapely.geometry import LineString, mapping

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_axes import axes
from subgrid.corridor_spacing import best_fit


def horizontal(a, b, y=0):
    return LineString([(a, y), (b, y)])


class LinkingTests(unittest.TestCase):
    def test_junction_gap_reversal_and_no_fragment_reuse(self):
        lines = [horizontal(0, 1000), horizontal(1700, 1000),
                 LineString([(1000, 0), (1000, 600)]), horizontal(3200, 2200)]
        result = list(lc.paths(lines, 866))
        self.assertEqual(len(result), 2)
        line, meta = result[0]
        self.assertEqual(list(line.coords), [(0, 0), (1000, 0), (1700, 0), (2200, 0), (3200, 0)])
        self.assertEqual(meta['fragments'], [0, 1, 3])
        self.assertEqual(meta['gaps_m'], [0, 500])
        self.assertAlmostEqual(meta['observed_fraction'], 2700 / 3200)
        self.assertEqual(result[1][1]['fragments'], [2])
        self.assertTrue(lc.eligible(meta, 289))
        self.assertEqual(len(list(lc.paths(lines, 15))), 3)

    def test_lateral_offset_wrong_direction_and_excessive_gap(self):
        for other in (horizontal(1700, 3000, 50), horizontal(700, 950),
                      horizontal(1900, 3000), LineString([(1200, 0), (1200, 900)])):
            self.assertEqual(len(list(lc.paths([horizontal(0, 1000), other], 866))), 2)

    def test_competing_ends_prefer_shorter_bridge_and_break_cycles(self):
        lines = [horizontal(0, 100), horizontal(200, 300), horizontal(220, 320)]
        links = list(lc.paths(lines, 500))
        self.assertEqual(links[0][1]['fragments'], [0, 1])
        ring = np.stack([np.cos(np.arange(21)*np.pi/10), np.sin(np.arange(21)*np.pi/10)], 1)*1000
        links = list(lc.paths([LineString(ring[i:i+2]) for i in range(20)], 15))
        self.assertEqual(len(links), 1)
        self.assertEqual(sorted(links[0][1]['fragments']), list(range(20)))
        self.assertFalse(lc.eligible(links[0][1], 289))

    def test_extent_and_observed_length_are_both_required(self):
        for extent, length, fraction in ((2889, 2889, 1), (3000, 3200, 1), (3000, 3000, 0.49)):
            self.assertFalse(lc.eligible({'extent_m': extent, 'length_m': length,
                                          'observed_fraction': fraction}, 289))

    def test_classes_unused_and_detector_layers_separate(self):
        fs = [{'geometry': mapping(horizontal(0, 1500)), 'properties': {'map': 'V5_LAS'}},
              {'geometry': mapping(horizontal(1700, 3200)), 'properties': {'map': 'MOSS_max'}}]
        self.assertEqual(lc.candidates(fs, 'dev', 289)[1], [])
        fs[1]['properties']['map'] = 'V5_LAS'
        result = lc.candidates(fs, 'dev', 289)[1]
        self.assertEqual([meta['rule'] for _, meta in result], ['gap3', 'gap6'])
        fs[1]['properties']['truth'] = 'road'
        self.assertEqual(lc.candidates(fs, 'dev', 289)[1], result)


class AxisTests(unittest.TestCase):
    def test_fragment_chords_tolerate_locally_bent_ends(self):
        lines = [LineString([(0, 0), (1000, 0), (1010, 25)]), horizontal(3100, 2000),
                 horizontal(30, 1010), LineString([(1500, -800), (1500, 800)])]
        result = list(axes(lines, 289))
        self.assertEqual(len(result), 1)
        line, meta = result[0]
        self.assertEqual(meta['fragments'], [0, 1, 2])
        self.assertAlmostEqual(line.length, 3100)
        self.assertTrue(0.65 < meta['coverage'] < 0.7)
        self.assertTrue(970 <= meta['max_gap_m'] <= 1000)

    def test_duplicate_fragments_cannot_fill_holes(self):
        a = horizontal(0, 700)
        self.assertEqual(list(axes([a, a, horizontal(2300, 3000)], 289)), [])
        self.assertEqual(list(axes([horizontal(0, 1500), horizontal(3400, 4900)], 289)), [])
        self.assertEqual(list(axes([horizontal(0, 1500), horizontal(2000, 3500, 200)], 289)), [])


class RadarTests(unittest.TestCase):
    def test_paired_ignores_missing_edge_data_in_saved_tower_records(self):
        tower = {'vv_span_ends': [None, -8., -6.], 'vv_span_mid': [-5., -9., -7.]}
        result = lc.paired([0, 1, 2], [{'way': 42}] * 3, tower)
        self.assertEqual(result['valid'], 2)
        self.assertEqual(result['mean_db'], 1.)
        self.assertIsNone(result['p'])

    def test_best_grid_counts_each_support_once(self):
        x = np.array([0, 290, 580, 870, 1210, 1450])
        fit = best_fit(x, lc.BANDS['narrow'])
        self.assertEqual(fit['period_m'], 290)
        self.assertEqual(fit['matches'], 5)
        self.assertFalse(fit['aligned'][4])
        self.assertEqual(fit['fraction'], 5 / 6)

    def test_reference_runs_break_on_missing_nodes_ways_and_distance(self):
        spans = [dict(way=1 if i < 3 else 2, nodes=[i, i+1], vcls='hv',
                      a=[300*i, 0], b=[300*(i+1), 0], mid=[300*i+150, 0]) for i in range(6)]
        spans[1]['nodes'] = [77, 2]
        self.assertEqual(list(lc.hv_runs(spans)), [[0], [1, 2], [3, 4, 5]])
        self.assertEqual(list(lc.hv_runs(spans, horizontal(600, 1500))), [[2], [3, 4]])
        spans[2]['mid'][1] = 45
        self.assertEqual(list(lc.hv_runs(spans, horizontal(600, 1500))), [[3, 4]])
        self.assertEqual(list(lc.hv_runs(spans, valid=[1, 0, 0, 1, 0, 1])), [[0], [3], [5]])

    def test_profile_samples_ground_in_bridge(self):
        line, _ = next(lc.paths([horizontal(0, 250), horizontal(750, 1000)], 600))
        grid = np.ones((5, 200))
        grid[2, 100] = 10
        pts, normal = las.profile_points(line)
        _, excess, valid = las.profile_excess(grid, [5, 0, 0, 0, -5, 12.5], pts, normal)
        self.assertTrue(valid.all())
        self.assertEqual(len(excess), 200)
        self.assertEqual(excess.argmax(), 100)
        self.assertAlmostEqual(excess[100], 10)

    def test_restricted_band_recovers_injected_period_and_repeats(self):
        values = np.random.default_rng(42).normal(0, 0.3, 1200)
        values[15::58] += 5
        a = las.comb_test(values, np.random.default_rng(0), lc.BANDS['narrow'])
        self.assertEqual(a, las.comb_test(values, np.random.default_rng(0), lc.BANDS['narrow']))
        self.assertEqual(a[2], 290)
        self.assertLess(a[1], 0.05)


if __name__ == '__main__':
    unittest.main()
