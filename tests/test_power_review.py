"""Small, offline checks for the fixed-candidate review."""
import unittest

import numpy as np
import shapely
from shapely.geometry import LineString

from subgrid import power_metrics as metrics
from subgrid.power_spans import coverage, other_runs
from subgrid.power_losses import road_context, strongest, stage_trace
from subgrid.power_span_trace import three_points
from subgrid.power_profile_worker import background
from subgrid.power_radar import batch


class MetricsTests(unittest.TestCase):
    def test_pool_counts_and_keep_nonmatches(self):
        big = dict(n_ref_power=90, n_ref_power_hit=60, n_det=90, n_det_power=45,
                   n_hv=90, hit_hv=60, area_km2=1)
        small = dict(n_ref_power=10, n_ref_power_hit=0, n_det=10, n_det_power=5,
                     n_mv=10, hit_mv=0, area_km2=1)
        scored = metrics.aggregate([big, small])
        self.assertAlmostEqual(scored['C'], .6)
        self.assertAlmostEqual(scored['K'], .5)
        self.assertAlmostEqual(scored['F'], .6/1.1)
        self.assertAlmostEqual(scored['unmatched_km_km2'], .25)

    def test_empty_detections(self):
        row = dict(n_ref_power=10, n_ref_power_hit=0, n_det=0, n_det_power=0, area_km2=1)
        scored = metrics.aggregate([row])
        self.assertIsNone(scored['F'])
        self.assertIsNone(scored['K'])
        self.assertEqual(scored['C'], 0)

    def test_median_on_short_segment(self):
        image = np.array([[0, .9, .4]], float)
        segment = LineString([(0, 5), (30, 5)])
        self.assertAlmostEqual(metrics.road_score(segment, image, [10,0,0,0,-10,10]), .4)
        with self.assertRaises(ValueError):
            metrics.road_score(segment, image*np.nan, [10,0,0,0,-10,10])

    def test_nearby_class_and_score_have_different_roles(self):
        it = dict(shape=(12, 12), transform=[10, 0, 0, 0, -10, 120])
        line = LineString([(5, 65), (85, 65)])
        segs = [dict(geom=line, baseline=.6, y='road'), dict(geom=line, baseline=.4, y='power')]
        rc = np.array([[9, 3], [9, 3], [7, 3], [10, 3]])
        cls = np.array([1, 2, 2, 1])
        np.testing.assert_array_equal(strongest(it, rc, cls, segs), [0, -1, 0, -1])
        np.testing.assert_array_equal(strongest(it, rc, cls, segs, power=True), [1, -1, 1, -1])

    def test_landscape_geometry(self):
        near, transverse = road_context(shapely.points([[0., 0.], [150., 200.]]), np.array([179., 5.]),
                                        np.array([[[-10., 20.], [200., 20.]], [[10., 20.], [10., -20.]]]))
        self.assertAlmostEqual(near[0], 20)
        self.assertTrue(np.isinf(near[1]))
        np.testing.assert_array_equal(transverse, [True, False])

    def test_empty_extraction(self):
        valid = np.ones((20,20), dtype=bool)
        it = dict(shape=valid.shape, transform=[10,0,0,0,-10,200], valid=valid)
        for ridge in [True, False]:
            trace, lines = stage_trace(it, np.zeros(valid.shape), ridge, np.array([[0,0]]), np.array([1]))
            self.assertFalse(any(v.any() for v in trace.values()))
            self.assertEqual(lines, [])


class SpanTests(unittest.TestCase):
    def test_runs_break_at_missing_support_invalid_span_or_way_change(self):
        spans = [dict(way=w, vcls='mv', nodes=(a, a+1))
                 for w, a in [(1,0), (1,1), (1,3), (2,4), (2,5), (2,6)]]
        self.assertEqual(list(other_runs(spans, [True]*4 + [False, True])), [[0,1], [2], [3], [5]])

    def test_separate_pieces_do_not_make_a_route(self):
        coords = np.array([[0, 0], [300, 0]])
        lines = [LineString([(x,0),(x,10)]) for x in (0,150,300)]
        meta = [{'moss_review':True, 'fragments':[i]} for i in range(3)]
        flags = coverage(coords, lines, lines, meta)
        self.assertTrue(flags['all_points'][0])
        self.assertFalse(flags['linked'][0])
        self.assertFalse(flags['shortlist'][0])
        self.assertTrue(three_points(lines, shapely.points([[[0,0],[150,0],[300,0]]]))[0])

    def test_bridge_only_and_rank_loss(self):
        coords = np.array([[0,0], [300,0]])
        pieces = [LineString([(0,0), (50,0)]), LineString([(250,0), (300,0)])]
        flags = coverage(coords, pieces, [LineString(coords)], [{'moss_review':False, 'fragments':[0,1]}])
        self.assertTrue(flags['linked'][0])
        self.assertFalse(flags['bare'][0])
        self.assertFalse(flags['shortlist'][0])
        self.assertFalse(flags['all_points'][0])

    def test_empty_paths(self):
        flags = coverage(np.array([[0,0], [300,0]]), [], [], [])
        self.assertFalse(any(v.any() for v in flags.values()))


class RadarTests(unittest.TestCase):
    def test_padded_median_matches_reference_even_at_ends(self):
        from scipy.ndimage import median_filter
        x = np.random.default_rng(42).normal(size=90)
        np.testing.assert_array_equal(background(x.tolist()), median_filter(x, 41, mode='nearest'))

    def test_local_batch_keeps_each_profile_separate(self):
        actual, record = batch({'a': [1.]*44, 'b': [2.]*60}, 'local')
        self.assertEqual(actual, {'a': [1.]*44, 'b': [2.]*60})
        self.assertEqual(record['host'], 'local')

    def test_invalid_profiles_cannot_be_sent(self):
        with self.assertRaises(ValueError):
            batch({'0': [float('nan')]}, 'local')


if __name__ == '__main__':
    unittest.main()
