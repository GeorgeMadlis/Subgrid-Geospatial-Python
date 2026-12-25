import unittest

import numpy as np
import shapely
from shapely.geometry import LineString

from subgrid import jepa_compare as jc
from subgrid import linear_v4 as v4


class CompareTest(unittest.TestCase):
    def test_tokens_to_cells(self):
        f = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
        c = jc.cells_from_tokens(f, (4, 7))
        self.assertEqual(c.shape, (4, 7, 2))
        self.assertTrue(np.isnan(c[:, 6]).all())
        np.testing.assert_array_equal(c[1, 3], f[0, 1])
        np.testing.assert_array_equal(c[3, 5], f[1, 2])

    def test_sample_points_match_sample_xy(self):
        rng = np.random.default_rng(3)
        items = []
        for _ in range(3):
            y = rng.choice([-1, 0, 1], size=(30, 40), p=[0.1, 0.85, 0.05]).astype(np.int8)
            items.append({'yP': y, 'X': rng.standard_normal((30, 40, 5)).astype(np.float32)})
        X, y = v4.sample_xy(items, [2, 0], [0, 1, 2, 3, 4], 'yP', max_pos=None, max_neg=200)
        pts = jc.sample_points(items, [2, 0], max_neg=200)
        X2 = np.vstack([items[i]['X'][p[:, 0], p[:, 1]] for i, p in zip([2, 0], pts)])
        np.testing.assert_array_equal(X, X2)

    def test_net_needed(self):
        self.assertEqual(jc.net_needed(63), 16)
        self.assertEqual(jc.net_needed(60), 15)

    def test_coverage_needs_one_line(self):
        spans = [{'a': [0, 0], 'b': [300, 0]}, {'a': [300, 0], 'b': [600, 0]}]
        pts = jc.span_points(spans)
        whole = [LineString([(0, 10), (600, 10)])]
        halves = [LineString([(0, 10), (200, 10)]), LineString([(200, 10), (600, 10)])]
        self.assertEqual(jc.covered(whole, pts, 40).tolist(), [True, True])
        self.assertEqual(jc.covered(halves, pts, 40).tolist(), [False, True])
        self.assertEqual(jc.covered([], pts, 40).tolist(), [False, False])

    def test_shortlist_stop_and_skip(self):
        rows = [{'length': 50}, {'length': 300}, {'length': 40}]
        order = [0, 1, 2]
        self.assertEqual(jc.shortlist(order, rows, 100).tolist(), [True, False, False])
        self.assertEqual(jc.shortlist(order, rows, 100, skip=True).tolist(), [True, False, True])

    def test_bridges(self):
        pieces = [LineString([(0, 0), (100, 0)]), LineString([(400, 0), (500, 0)])]
        line = LineString([(0, 0), (500, 0)])
        br = jc.bridges(line, pieces)
        self.assertEqual(len(br), 1)
        self.assertAlmostEqual(br[0].length, 298, delta=1)


if __name__ == '__main__':
    unittest.main()
