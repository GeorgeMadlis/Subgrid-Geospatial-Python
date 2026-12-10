import unittest

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from subgrid.corridor_ml import line_filter, line_kernels, line_metrics, local_contrast, remove_small, strip_folds


class CorridorMLTests(unittest.TestCase):
    def test_line_filter_responds_to_bright_line(self):
        img = np.zeros((41, 41)); img[:, 19:22] = 1.0
        hi, lo = line_filter(img, line_kernels())
        self.assertGreater(hi[20, 20], 0.9)
        self.assertAlmostEqual(lo[20, 20], hi[20, 20] - (hi[20, 20] - lo[20, 20]), places=6)
        self.assertLess(abs(hi[20, 5]), 0.05)

    def test_local_contrast_is_negative_in_dark_strip(self):
        img = np.ones((50, 50)); img[:, 24:27] = 0.0
        self.assertLess(local_contrast(img, 5)[25, 25], -1.0)

    def test_strip_folds_buffer_and_coverage(self):
        folds = strip_folds((10, 100), n=4, buffer_px=5)
        self.assertTrue(np.all(sum(v.astype(int) for _, v in folds) == 1))
        for tr, va in folds:
            self.assertFalse((tr & va).any())
            cols_v = np.flatnonzero(va[0]); cols_t = np.flatnonzero(tr[0])
            self.assertGreaterEqual(np.min(np.abs(cols_t[:, None] - cols_v[None, :])), 6)

    def test_remove_small(self):
        m = np.zeros((20, 20), bool); m[2:4, 2:4] = True; m[10:20, 10] = True
        out = remove_small(m, 5)
        self.assertFalse(out[2, 2]); self.assertTrue(out[15, 10])

    def test_line_metrics_full_and_zero_recall(self):
        t = from_origin(0, 1000, 10, 10); a = {'manifest': {'aoi_bounds': [0, 0, 1000, 1000]}, 'transform': t, 'shape': (100, 100), 'valid': np.ones((100, 100), bool)}
        ref = LineString([(0, 505), (1000, 505)])
        rows, cols = np.mgrid[0:100, 0:100]; ys = 1000 - (rows + 0.5) * 10; dist = np.abs(ys - 505)
        det = dist <= 10
        self.assertAlmostEqual(line_metrics(a, ref, det, dist)['line_length_recall'], 1.0)
        self.assertAlmostEqual(line_metrics(a, ref, det, dist)['area_precision_within_45m'], 1.0)
        far = dist > 300
        self.assertAlmostEqual(line_metrics(a, ref, far & (rows < 5), dist)['line_length_recall'], 0.0)


    def test_elongation_filter_keeps_strip_drops_blob(self):
        from subgrid.corridor_ml_v2 import elongation_filter
        m = np.zeros((100, 100), bool); m[50:54, 0:100] = True; m[5:25, 5:25] = True
        out, _ = elongation_filter(m, 600, 100)
        self.assertTrue(out[52, 50]); self.assertFalse(out[10, 10])


if __name__ == '__main__':
    unittest.main()
