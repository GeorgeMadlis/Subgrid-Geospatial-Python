import unittest

import numpy as np

from subgrid.corridor_ml_v3 import (
    KERN_NARROW,
    bend_safe_segment_filter,
    bilateral_line_features,
    postprocess_v3,
    ring_median_contrast,
)


class CorridorMLV3Tests(unittest.TestCase):
    def test_constant_image_has_no_boundary_line_response(self):
        img = np.full((51, 51), 0.4, dtype='float32')
        outputs = bilateral_line_features(img, KERN_NARROW)
        for response in outputs:
            np.testing.assert_allclose(response, 0, atol=1e-6)

    def test_bilateral_line_detects_strip_and_rejects_step_edge(self):
        # Bright 30 m corridor in dark forest -> strong positive bilateral response
        corridor = np.zeros((51, 51), dtype='float32')
        corridor[:, 24:27] = 1.0
        pos_c, _, coh_c, _, _, _ = bilateral_line_features(corridor, KERN_NARROW)
        self.assertGreater(pos_c[25, 25], 0.85)
        self.assertGreater(coh_c[25, 25], 0.5)

        # Clear-cut step edge: dark on left, bright everywhere on right -> bilateral near zero
        step = np.zeros((51, 51), dtype='float32')
        step[:, 25:] = 1.0
        pos_s, neg_s, _, _, _, _ = bilateral_line_features(step, KERN_NARROW)
        self.assertLess(pos_s[25, 25], 0.15)
        self.assertLess(neg_s[25, 25], 0.15)

    def test_ring_median_contrast_ignores_narrow_strip(self):
        img = np.ones((80, 80), dtype='float32') * 0.2
        img[:, 38:41] = 0.8
        rc = ring_median_contrast(img, box_m=300.0)
        self.assertGreater(rc[40, 39], 10.0)
        self.assertLess(abs(rc[40, 10]), 0.1)

    def test_postprocess_bridges_gap_survives_bend_and_drops_blob(self):
        prob = np.zeros((100, 100), dtype='float32')
        # L-shaped bent corridor with a 50 m (5 px) field gap
        prob[20:23, 10:40] = 0.85
        prob[20:23, 45:75] = 0.85
        prob[20:70, 72:75] = 0.85
        # Compact 160m x 160m clear-cut blob
        prob[65:81, 15:31] = 0.90

        det = postprocess_v3(prob, threshold=0.6, bridge_px=11, min_length_m=450, max_width_m=80.0, mask_to_orig=True)
        self.assertTrue(det[21, 25])
        self.assertTrue(det[21, 60])
        self.assertTrue(det[50, 73])
        self.assertFalse(det[72, 22])

    def test_bend_safe_segment_filter_allows_turn(self):
        m = np.zeros((80, 80), bool)
        m[10:13, 10:60] = True
        m[10:60, 57:60] = True
        kept = bend_safe_segment_filter(m, min_length_m=600, max_width_m=80.0)
        self.assertTrue(kept[11, 30])
        self.assertTrue(kept[40, 58])


if __name__ == '__main__':
    unittest.main()
