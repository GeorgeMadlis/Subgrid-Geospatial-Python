import unittest

import numpy as np
from shapely.geometry import LineString

from subgrid.linear_v4 import extract_lines, hessian_strips, link_gaps, oriented_integration
from subgrid.linear_v4_data import etak_class, osm_class

T = np.array([10.0, 0.0, 0.0, 0.0, -10.0, 2000.0])   # 10 m grid, origin (0, 2000)


class StripFeatureTests(unittest.TestCase):
    def test_hessian_finds_dark_vertical_strip_with_vertical_direction(self):
        x = np.ones((80, 80))
        x[:, 38:42] = 0.2
        (v, sv, av), (r, sr, ar) = hessian_strips(x)
        self.assertGreater(v[40, 40], 5 * v[40, 10] + 1e-6)
        # along-strip direction is vertical: angle ~ +-pi/2 in (col, row) coordinates
        self.assertAlmostEqual(abs(np.cos(av[40, 40])), 0.0, places=1)

    def test_oriented_integration_prefers_aligned_evidence(self):
        E = np.zeros((90, 90))
        E[:, 45] = 1.0
        aligned, _ = oriented_integration(E, np.full_like(E, np.pi / 2), 15)
        crossed, _ = oriented_integration(E, np.zeros_like(E), 15)
        self.assertGreater(aligned[45, 45], 5 * crossed[45, 45])


class LineExtractionTests(unittest.TestCase):
    def test_straight_strip_kept_and_wide_blob_rejected(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 0.3, (150, 200)).astype('float32')
        p[70:73, 10:190] = 0.9                 # 1.8 km long, 30 m wide strip
        p[10:40, 20:60] = 0.9                  # 300 x 400 m blob (clear-cut like)
        valid = np.ones_like(p, bool)
        segs = extract_lines(p, valid, T)
        long_ = [s for s in segs if s['geom'].length > 1000]
        self.assertEqual(len(long_), 1)
        y = 2000 - 10 * 71.5
        self.assertTrue(all(abs(c[1] - y) < 20 for c in long_[0]['geom'].coords))
        in_blob = [s for s in segs if s['geom'].centroid.y > 2000 - 10 * 45]
        self.assertEqual(in_blob, [])

    def test_gap_linking_bridges_collinear_segments_only(self):
        a = LineString([(0, 0), (500, 0)])
        b = LineString([(580, 0), (1000, 0)])
        c = LineString([(560, 60), (560, 400)])
        links = link_gaps([a, b, c])
        self.assertEqual(len(links), 1)
        self.assertAlmostEqual(links[0].length, 80.0)


class ClassMappingTests(unittest.TestCase):
    def test_etak_and_osm_classes(self):
        self.assertEqual(etak_class('e_601_elektriliin_j', {'nimipinge': 330}), 1)
        self.assertEqual(etak_class('e_601_elektriliin_j', {'nimipinge': 10}), 2)
        self.assertEqual(etak_class('e_501_tee_j', {'tyyp_tekst': 'Rada'}), 20)
        self.assertEqual(etak_class('e_501_tee_j', {'tyyp_tekst': 'Kõrvalmaantee'}), 3)
        self.assertEqual(etak_class('e_501_tee_j', {'tyyp_tekst': 'Muu tee'}), 4)
        self.assertEqual(etak_class('e_203_vooluveekogu_j', {'tyyp_tekst': 'Kraav', 'laius': 30}), 8)
        self.assertEqual(etak_class('e_203_vooluveekogu_j', {'tyyp_tekst': 'Kraav', 'laius': 20}), 21)
        self.assertEqual(etak_class('e_203_vooluveekogu_j', {'tyyp_tekst': 'Jõgi', 'laius': 40}), 22)
        self.assertEqual(osm_class({'highway': 'track'}), 4)
        self.assertEqual(osm_class({'highway': 'footway'}), 20)
        self.assertEqual(osm_class({'power': 'line', 'voltage': '110000'}), 1)
        self.assertEqual(osm_class({'man_made': 'cutline'}), 6)


if __name__ == '__main__':
    unittest.main()
