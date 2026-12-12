import unittest

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString

from subgrid.linear_v5 import ridge_nms_mask, straight_run_features


class RidgeNmsTests(unittest.TestCase):
    def test_wide_blurred_strip_gives_one_pixel_centreline(self):
        p = np.zeros((60, 80), 'float32')
        p[27:34, :] = 1.0                      # 7 px wide strip
        p = ndimage.gaussian_filter(p, 1.5)
        valid = np.ones_like(p, bool)
        m = ridge_nms_mask(p, valid, low=0.4, high=0.6)
        cols = m[:, 10:70]
        self.assertTrue(np.all(cols.sum(0) == 1))          # exactly one ridge pixel per column
        self.assertTrue(np.all(np.abs(np.argmax(cols, 0) - 30) <= 1))

    def test_low_isolated_ridge_dropped(self):
        p = np.zeros((40, 40), 'float32')
        p[20, 5:35] = 0.5                      # never reaches the high threshold
        valid = np.ones_like(p, bool)
        self.assertFalse(ridge_nms_mask(p, valid, low=0.4, high=0.6).any())


class StraightRunTests(unittest.TestCase):
    def test_power_like_polyline_has_long_runs(self):
        straight = {'geom': LineString([(0, 0), (800, 0), (1600, 300)])}
        f = straight_run_features(straight)
        self.assertGreaterEqual(f['run_max_m'], 799)
        self.assertGreater(f['run_frac_ge300'], 0.99)
        t = np.linspace(0, np.pi, 80)
        curve = {'geom': LineString(np.column_stack([500 * np.cos(t), 500 * np.sin(t)]))}
        g = straight_run_features(curve)
        self.assertLess(g['run_max_m'], 300)
        self.assertGreater(g['angle_pts_per_km'], f['angle_pts_per_km'])


if __name__ == '__main__':
    unittest.main()
