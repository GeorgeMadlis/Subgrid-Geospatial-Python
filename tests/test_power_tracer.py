import math
import unittest

import numpy as np
import shapely
from shapely.geometry import LineString

from subgrid import power_tracer as pt

T = [10.0, 0.0, 0.0, 0.0, -10.0, 3000.0]


def synthetic(angle_deg, gap=None, length=2000.0, start=(500.0, 500.0)):
    """A 30 m wide line of probability 0.9 on a 300 x 300 grid of 10 m cells, background 0.05."""
    rows, cols = np.mgrid[0:300, 0:300]
    x, y = T[2] + (cols + 0.5) * 10, T[5] + (rows + 0.5) * -10
    a = math.radians(angle_deg)
    u = (x - start[0]) * math.cos(a) + (y - start[1]) * math.sin(a)
    v = -(x - start[0]) * math.sin(a) + (y - start[1]) * math.cos(a)
    on = (np.abs(v) <= 15) & (u >= 0) & (u <= length)
    if gap is not None:
        on &= ~((u >= gap[0]) & (u <= gap[1]))
    p = np.where(on, 0.9, 0.05).astype('float32')
    ref = LineString([start, (start[0] + length * math.cos(a), start[1] + length * math.sin(a))])
    return p, np.ones_like(p, bool), ref


class TracerTests(unittest.TestCase):
    def trace(self, p, valid, p_stop=0.3):
        field = pt.Field(p, valid, T, pt.FIXED['smooth_px'], pt.FIXED['p_floor'])
        return field, pt.trace_area(field, valid, pt.FIXED, p_stop, seed=1, raw=p)

    def test_seed_bearing_follows_the_ridge(self):
        for angle in (0, 30, 75, 120):
            p, valid, _ = synthetic(angle)
            field = pt.Field(p, valid, T, pt.FIXED['smooth_px'], 0.02)
            _, theta, _ = next(pt.seeds(field, valid, pt.FIXED, p))
            diff = (math.degrees(theta) - angle + 90) % 180 - 90
            self.assertLessEqual(abs(diff), 7.5, angle)  # 5° scan bins on a staircased raster line

    def test_traces_a_line_across_a_short_gap_and_stops_at_its_end(self):
        p, valid, ref = synthetic(30, gap=(900, 960))
        _, (paths, meta) = self.trace(p, valid)
        self.assertEqual(len(paths), 1)
        line = paths[0]
        self.assertGreater(line.length, 0.9 * ref.length)
        self.assertLess(line.length, 1.1 * ref.length)
        samples = shapely.line_interpolate_point(ref, np.arange(0, ref.length, 20))
        self.assertTrue((shapely.distance(line, samples) <= 40).all())
        self.assertGreater(meta[0]['bridged_m'], 0)

    def test_a_long_gap_splits_the_line(self):
        p, valid, _ = synthetic(30, gap=(800, 1100))
        _, (paths, _) = self.trace(p, valid)
        self.assertEqual(len(paths), 2)

    def test_no_seed_on_background(self):
        p = np.full((100, 100), 0.05, 'float32')
        _, (paths, _) = self.trace(p, np.ones_like(p, bool))
        self.assertEqual(paths, [])

    def test_shortlist_stops_before_exceeding_the_budget(self):
        rows = [{'length': 500.0}, {'length': 400.0}, {'length': 300.0}]
        chosen = pt.shortlist([0, 1, 2], rows, 950.0)
        self.assertEqual(chosen.tolist(), [True, True, False])

    def test_tracing_is_deterministic(self):
        p, valid, _ = synthetic(60)
        _, (a, _) = self.trace(p, valid)
        _, (b, _) = self.trace(p, valid)
        self.assertEqual([x.wkb for x in a], [x.wkb for x in b])


if __name__ == '__main__':
    unittest.main()
