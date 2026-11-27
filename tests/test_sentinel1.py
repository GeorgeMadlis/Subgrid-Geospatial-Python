import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Geod
from shapely.geometry import box, mapping

from subgrid.sentinel1 import auc_darker, gamma0, interp_grid, local_contrast, select, shifted_gcps


def item(fid, product, orbit, foot, mode='IW', pols=('VV', 'VH')):
    return {'id': fid, 'geometry': mapping(foot), 'properties': {
        'platform': 'sentinel-1a', 'sat:absolute_orbit': orbit, 's1:product_identifier': product,
        'sar:instrument_mode': mode, 'sar:polarizations': list(pols), 'datetime': f'2025-08-{orbit:02d}T00:00:00Z'}}


class Selection(unittest.TestCase):
    def test_one_product_per_pass(self):
        aoi = box(0.4, 0.4, 0.6, 0.6)
        chosen, skipped = select([
            item('P1_ABC', 'P1_ABC_X', 1, box(0, 0, 1, 1)),
            item('P1', 'P1_ABC_X', 1, box(0, 0, 1, 1)),              # duplicate catalogue record
            item('P2_EDGE', 'P2_EDGE_X', 2, box(0.3, 0.3, 0.7, 0.7)),
            item('P2_MID', 'P2_MID_X', 2, box(-1, -1, 2, 2)),        # adjacent slice, wider margin
            item('P3', 'P3_X', 3, box(0.5, 0.5, 1, 1)),              # does not cover AOI
            item('P4', 'P4_X', 4, box(0, 0, 1, 1), pols=('VV',)),    # single polarisation
        ], aoi)
        self.assertEqual([f['id'] for f in chosen], ['P1_ABC', 'P2_MID'])
        reasons = {s['id']: s['reason'] for s in skipped}
        self.assertTrue(reasons['P1'].startswith('duplicate'))
        self.assertTrue(reasons['P2_EDGE'].startswith('adjacent slice'))
        self.assertEqual(reasons['P3'], 'footprint does not cover AOI')
        self.assertEqual(reasons['P4'], 'not IW VV+VH')


class Radiometry(unittest.TestCase):
    def test_interp_grid_reproduces_bilinear_field(self):
        lines = np.array([0., 10.]); pixels = [np.array([0., 5., 20.]), np.array([0., 20.])]
        f = lambda r, c: 2 * r + 3 * c + 1
        values = [f(0, p) for p in pixels[0]], [f(10, p) for p in pixels[1]]
        out = interp_grid(lines, pixels, [np.array(v) for v in values], np.array([0., 4., 10.]), np.array([1., 7., 20.]))
        np.testing.assert_allclose(out, f(np.array([0., 4., 10.])[:, None], np.array([1., 7., 20.])[None, :]))

    def test_gamma0_calibration_and_noise(self):
        cal = ET.fromstring('<calibration><calibrationVectorList>'
                            '<calibrationVector><line>0</line><pixel>0 10</pixel><gamma>2 2</gamma></calibrationVector>'
                            '<calibrationVector><line>10</line><pixel>0 10</pixel><gamma>2 2</gamma></calibrationVector>'
                            '</calibrationVectorList></calibration>')
        noise = ET.fromstring('<noise><noiseRangeVectorList>'
                              '<noiseRangeVector><line>0</line><pixel>0 10</pixel><noiseRangeLut>20 20</noiseRangeLut></noiseRangeVector>'
                              '<noiseRangeVector><line>10</line><pixel>0 10</pixel><noiseRangeLut>20 20</noiseRangeLut></noiseRangeVector>'
                              '</noiseRangeVectorList><noiseAzimuthVectorList><noiseAzimuthVector><firstAzimuthLine>0</firstAzimuthLine>'
                              '<firstRangeSample>0</firstRangeSample><lastAzimuthLine>10</lastAzimuthLine><lastRangeSample>10</lastRangeSample>'
                              '<line>0 10</line><noiseAzimuthLut>0.5 0.5</noiseAzimuthLut></noiseAzimuthVector></noiseAzimuthVectorList></noise>')
        g = gamma0(np.array([[10, 0], [2, 10]], dtype='uint16'), cal, noise, 3, 4)
        self.assertAlmostEqual(g[0, 0], (100 - 10) / 4, places=5)   # noise = range 20 x azimuth 0.5
        self.assertTrue(np.isnan(g[0, 1]))                          # DN 0 is nodata
        self.assertAlmostEqual(g[1, 0], 1e-5, places=8)             # below noise: floored


class Geometry(unittest.TestCase):
    def test_higher_scatterer_moves_away_from_sensor(self):
        gcp = {'line': 100., 'pixel': 200., 'longitude': 24.6, 'latitude': 58.44, 'height': 15.,
               'incidenceAngle': 45., 'look_azimuth': 90.}
        (g,) = shifted_gcps([gcp], 90, 150, 25.)
        self.assertEqual((g.row, g.col), (10.5, 50.5))
        az, _, dist = Geod(ellps='WGS84').inv(24.6, 58.44, g.x, g.y)
        self.assertAlmostEqual(dist, 10.0, places=3)                # (25 - 15) / tan(45 deg)
        self.assertAlmostEqual(az % 360, 90, delta=0.01)
        (u,) = shifted_gcps([gcp], 90, 150, None)
        self.assertEqual((u.x, u.y), (24.6, 58.44))


class Contrast(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(auc_darker(np.array([1., 2.]), np.array([3., 4., 5.])), 1.0)
        self.assertEqual(auc_darker(np.array([3., 3.]), np.array([3., 3.])), 0.5)
        self.assertEqual(auc_darker(np.array([5., np.nan]), np.array([1., 2.])), 0.0)

    def test_local_contrast_flattens_fields_and_keeps_lines(self):
        img = np.zeros((80, 80)); img[:, 40:] = -6.0           # dark field on the right
        img[20, :] = img[20, :] - 3.0                          # narrow dark line across both
        lc = local_contrast(img, 8)
        self.assertLess(lc[20, 10], -1.5); self.assertLess(lc[20, 70], -1.5)
        self.assertLess(abs(lc[60, 10] - lc[60, 70]), 0.3)     # field interiors no longer differ
        self.assertTrue(math.isfinite(lc[0, 0]))


if __name__ == '__main__': unittest.main()
