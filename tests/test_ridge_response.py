import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from shapely.geometry import LineString

from subgrid import ridge_response as rr


T = [10.0, 0.0, 0.0, 0.0, -10.0, 1000.0]          # 10 m cells, origin (0, 1000)


class ResponseTests(unittest.TestCase):
    def test_only_requested_caches_are_opened_and_hashed(self):
        with TemporaryDirectory() as tmp, patch.object(rr.v4, 'CACHE', Path(tmp)):
            path = Path(tmp) / 'train.npz'
            cube = np.ones((1, 2, 1))
            np.savez(path, valid=np.ones((1, 2), bool), yP=np.array([[0, 1]]),
                     n3=['a'], n4=['b'], X3=cube, X4=2*cube)
            refit = {'cache_sha256': {'train': rr.sha(path), 'outer': 'no such file'}}
            item, = rr.training_items(['train'], refit)
            np.testing.assert_array_equal(item['X'], [[[1, 2], [1, 2]]])
            refit['cache_sha256']['train'] = 'changed'
            with self.assertRaisesRegex(SystemExit, 'cache differs'):
                rr.training_items(['train'], refit)

    def test_missing_position_cannot_be_ranked_as_a_maximum(self):
        with self.assertRaises(ValueError):
            rr.pct_of([0.3, np.nan, 0.2], np.array([0.1, 0.2, 0.3]))

    def test_percentile_map_ignores_nan(self):
        p = np.array([[0.1, 0.2], [np.nan, 0.4]])
        pm, s = rr.percentile_map(p)
        np.testing.assert_allclose(pm[[0, 0, 1], [0, 1, 1]], [100 / 3, 200 / 3, 100])
        self.assertTrue(np.isnan(pm[1, 0]))
        self.assertAlmostEqual(rr.pct_of(0.25, s), 200 / 3)

    def test_position_peak_radius(self):
        p = np.zeros((100, 100))
        p[50, 50] = 0.9                               # centre (505, 495)
        xy = rr.cell_centres(p.shape, T)
        pk = rr.position_peaks(p, xy, np.array([[505.0, 535.0], [505.0, 545.0]]))
        np.testing.assert_allclose(pk, [0.9, 0.0])    # 40 m reaches it, 50 m does not

    def test_contrast_rank_invariant_and_signed(self):
        p = np.full((100, 100), 0.1)
        p[:, 48:52] = 0.8                             # vertical ridge at x 480-520 fills the 15 m band
        xy = rr.cell_centres(p.shape, T)
        c = rr.axis_contrast(p, xy, [500.0, 900.0], [500.0, 200.0])
        self.assertAlmostEqual(c, 0.7)
        # A strictly increasing rescaling leaves the percentile contrast unchanged.
        pm, _ = rr.percentile_map(p)
        pm2, _ = rr.percentile_map(p ** 3)
        self.assertAlmostEqual(rr.axis_contrast(pm, xy, [500.0, 900.0], [500.0, 200.0]),
                               rr.axis_contrast(pm2, xy, [500.0, 900.0], [500.0, 200.0]))

    def test_backgrounds_respect_validity_and_clearance(self):
        span = {'a': [500.0, 900.0], 'b': [500.0, 600.0]}
        power = LineString([(850, 0), (850, 1000)])   # 350 m east: the +x copy at 800 is within 100 m
        bg = rr.backgrounds(span, lambda q: 0 <= q[0] <= 1000 and 0 <= q[1] <= 1000, power)
        self.assertEqual(len(bg), 1)
        np.testing.assert_allclose(bg[0][:, 0], 200.0)
        only_east = rr.backgrounds(span, lambda q: q[0] > 600, None)
        self.assertEqual(len(only_east), 1)
        np.testing.assert_allclose(only_east[0][:, 0], 800.0)


if __name__ == '__main__':
    unittest.main()
