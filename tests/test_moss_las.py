import unittest

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString

from subgrid.moss_las_eval import chain_lengths, comb_test


class ChainTests(unittest.TestCase):
    def test_collinear_segments_join_and_crossing_does_not(self):
        segs = [{'geom': LineString([(0, 0), (300, 0)])}, {'geom': LineString([(300, 0), (700, 0)])},
                {'geom': LineString([(300, 0), (300, 250)])}]
        lengths, roots = chain_lengths(segs)
        self.assertAlmostEqual(lengths[0], 700.0)
        self.assertAlmostEqual(lengths[1], 700.0)
        self.assertAlmostEqual(lengths[2], 250.0)
        self.assertEqual(roots[0], roots[1])


class CombTests(unittest.TestCase):
    def test_strong_periodic_spikes_detected_and_noise_not(self):
        rng = np.random.default_rng(0)
        noise = ndimage.uniform_filter1d(rng.normal(0, 1.2, 1200), 3)      # 6 km at 5 m
        spikes = noise.copy()
        spikes[np.arange(20, 1200, 58)] += 4.0                              # 290 m period
        self.assertLess(comb_test(spikes, np.random.default_rng(1))[1], 0.05)
        self.assertGreater(comb_test(noise, np.random.default_rng(1))[1], 0.05)

    def test_short_profile_returns_nan(self):
        z, p, per, k = comb_test(np.zeros(50), np.random.default_rng(0))
        self.assertTrue(np.isnan(p))


if __name__ == '__main__':
    unittest.main()
