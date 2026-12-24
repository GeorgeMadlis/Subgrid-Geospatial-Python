"""Synthetic checks for the corridor rescoring rules (tasks/power-corridor-rescore-rules.md, section 8)."""
import math
import unittest

import numpy as np
import shapely
from shapely.geometry import LineString

from subgrid import power_corridor_rescore as R


def area(ref=()):
    return dict(aid='synthetic', transform=np.array([10.0, 0, 0, 0, -10.0, 5000.0]), shape=(500, 500),
                valid=np.ones((500, 500), bool), bounds=(0.0, 0.0, 5000.0, 5000.0), ref=list(ref))


def line(n, coords, source='etak', kv=330.0):
    return R.make_line(LineString(coords), n, source=source, kv=kv)


def horizontal(n, y, x0=500.0, x1=4500.0, **kw):
    return line(n, [(x0, y), (x1, y)], **kw)


def build(lines, **kw):
    S = R.structure(area(), lines, **kw)
    S['current'] = R.resolve(S)
    return S


def kinds(S):
    return sorted(u['kind'] for u in S['units'])


class Angles(unittest.TestCase):
    def test_parallel_modulo_180(self):
        self.assertTrue(R.parallel(1.0, 179.0))
        self.assertTrue(R.parallel(10.0, 170.0))      # exactly 20 degrees
        self.assertFalse(R.parallel(10.0, 165.0))
        self.assertTrue(R.parallel(175.0, 15.0))
        self.assertFalse(R.parallel(175.0, 16.0))
        self.assertFalse(R.parallel(0.0, 90.0))
        self.assertTrue(R.parallel(0.0, 180.0))


class Grouping(unittest.TestCase):
    def test_lines_60_m_apart_merge(self):
        S = build([horizontal(0, 2500), horizontal(1, 2560)])
        self.assertEqual(kinds(S), ['auto'])
        self.assertAlmostEqual(S['units'][0]['width'], 60.0, places=6)
        self.assertEqual(S['lines'][0]['system'], S['lines'][1]['system'])

    def test_lines_105_m_apart_do_not_merge(self):
        S = build([horizontal(0, 2500), horizontal(1, 2605)])
        self.assertEqual(kinds(S), ['single', 'single'])

    def test_lines_at_0_90_180_m_are_referred_to_the_user(self):
        S = build([horizontal(0, 2500), horizontal(1, 2590), horizontal(2, 2680)])
        self.assertEqual(kinds(S), ['chain'])
        self.assertAlmostEqual(S['units'][0]['width'], 180.0, places=6)
        units = R.resolve(S)
        self.assertEqual([u['kind'] for u in units], ['open'])

    def test_overlap_under_200_m_does_not_merge(self):
        S = build([horizontal(0, 2500), horizontal(1, 2560, x0=2000, x1=2190)])
        self.assertNotIn('auto', kinds(S))
        S = build([horizontal(0, 2500), horizontal(1, 2560, x0=2000, x1=2215)])
        self.assertIn('auto', kinds(S))

    def test_etak_and_osm_copies_count_once(self):
        S = build([horizontal(0, 2505, source='osm'), horizontal(1, 2500, source='etak')])
        etak, osm = S['lines'][1], S['lines'][0]
        self.assertTrue(etak['kept'].all())
        self.assertFalse(osm['kept'].any())
        self.assertEqual(kinds(S), ['single'])
        d = R.reference_set(S, R.VARIANTS['D'])
        s0 = R.reference_set(S, R.VARIANTS['S0'])
        self.assertEqual(len(d['deg']), len(etak['s']))
        self.assertEqual(len(s0['deg']), 2 * len(etak['s']))
        self.assertEqual(etak['system'], osm['system'])

    def test_higher_voltage_line_is_kept(self):
        S = build([horizontal(0, 2505, kv=110.0), horizontal(1, 2500, kv=330.0)])
        self.assertTrue(S['lines'][1]['kept'].all())
        self.assertFalse(S['lines'][0]['kept'].any())

    def test_crossing_lines_stay_separate(self):
        S = build([horizontal(0, 2500), line(1, [(2500.0, 500.0), (2500.0, 4500.0)])])
        self.assertEqual(kinds(S), ['single', 'single'])
        self.assertTrue(all(L['kept'].all() for L in S['lines']))
        self.assertNotEqual(S['lines'][0]['system'], S['lines'][1]['system'])

    def test_user_split_and_group(self):
        S = R.structure(area(), [horizontal(0, 2500), horizontal(1, 2590), horizontal(2, 2680)])
        chain = S['units'][0]
        ids = [S['pieces'][p]['id'] for p in chain['pieces']]
        units = R.resolve(S, {chain['id']: {'decision': 'split', 'groups': [ids[:2], ids[2:]]}})
        self.assertEqual(sorted(u['kind'] for u in units), ['user', 'user'])
        self.assertEqual(sorted(len(u['lines']) for u in units), [1, 2])
        units = R.resolve(S, {chain['id']: {'decision': 'group'}})
        self.assertEqual([u['kind'] for u in units], ['user'])
        with self.assertRaises(ValueError):
            R.resolve(S, {chain['id']: {'decision': 'split', 'groups': [ids[:1]]}})


class Samples(unittest.TestCase):
    def test_stations_match_ref_samples(self):
        g = LineString([(500.0, 2500.0), (4500.0, 2600.0)])
        feature = {'type': 'Feature', 'geometry': shapely.geometry.mapping(g), 'properties': {'cls': 1}}
        a = area([feature])
        L = R.make_line(g, 0)
        R.add_stations(L, a)
        self.assertTrue(np.array_equal(R.v4.ref_samples(a)[1], L['rc'][L['valid']]))

    def test_both_clearing_edges_count_once_in_c(self):
        S = build([horizontal(0, 2500), horizontal(1, 2560)])
        n = len(S['lines'][0]['s'])
        ref = R.reference_set(S, R.VARIANTS['S2'])
        self.assertEqual(len(ref['deg']), n)                       # one sample per cross-section
        self.assertTrue(np.allclose(ref['hi'] - ref['lo'], 60.0))
        edges = np.asarray([LineString([(400.0, 2470.0), (4600.0, 2470.0)]),
                            LineString([(400.0, 2590.0), (4600.0, 2590.0)])], dtype=object)
        hit = R.transect_hits(ref['xy'], ref['t'], ref['deg'], ref['lo'], ref['hi'], R.T_PRIMARY, edges,
                              shapely.STRtree(edges), True)
        self.assertEqual(int(hit.sum()), n)                        # counted once, not twice

    def test_perpendicular_detection_fails_s2(self):
        S = build([horizontal(0, 2500)])
        ref = R.reference_set(S, R.VARIANTS['S2'])
        steep = np.asarray([LineString([(2400.0, 2400.0), (2400.0 + 200 / math.tan(math.radians(60)), 2600.0)])],
                           dtype=object)
        tree = shapely.STRtree(steep)
        args = (ref['xy'], ref['t'], ref['deg'], ref['lo'], ref['hi'], R.T_PRIMARY, steep, tree)
        self.assertGreater(R.transect_hits(*args, False).sum(), 0)  # S1: the crossing meets the transects
        self.assertEqual(R.transect_hits(*args, True).sum(), 0)     # S2: not within 20 degrees
        along = np.asarray([LineString([(400.0, 2530.0), (4600.0, 2530.0)])], dtype=object)
        hit = R.transect_hits(ref['xy'], ref['t'], ref['deg'], ref['lo'], ref['hi'], R.T_PRIMARY, along,
                              shapely.STRtree(along), True)
        self.assertTrue(hit.all())

    def test_signed_offset(self):
        xy = np.array([[2500.0, 2500.0]])
        t = np.array([[1.0, 0.0]])
        g = np.asarray([LineString([(0.0, 2420.0), (5000.0, 2420.0)])], dtype=object)
        off = R.parallel_offsets(xy, t, np.array([0.0]), g, shapely.STRtree(g))
        self.assertAlmostEqual(off[0], -80.0)


class Classes(unittest.TestCase):
    def test_class_order(self):
        self.assertEqual(R.span_class(True, [1, 1, 1], [1, 1, 1], [1, 1, 1]), 'U')
        self.assertEqual(R.span_class(False, [1, 1, 1], [1, 1, 1], [1, 1, 1]), 'A')
        self.assertEqual(R.span_class(False, [1, 1, 0], [1, 1, 1], [1, 1, 1]), 'B1')
        self.assertEqual(R.span_class(False, [1, 1, 0], [1, 0, 1], [1, 1, 1]), 'B2')
        self.assertEqual(R.span_class(False, [0, 0, 0], [0, 0, 0], [1, 0, 1]), 'C2')
        self.assertEqual(R.span_class(False, [0, 0, 0], [0, 0, 0], [0, 0, 1]), 'C1')
        self.assertEqual(R.span_class(False, [0, 0, 0], [0, 0, 0], [0, 0, 0]), 'C0')

    def test_chance_rates_quoted_in_the_rules(self):
        p = 0.3
        self.assertAlmostEqual(3 * p * (1 - p) ** 2, 0.441)
        self.assertAlmostEqual(3 * p ** 2 * (1 - p), 0.189)

    def test_shifts_weight_each_span_equally(self):
        a = R.shift_shares(['A'] * 6)
        b = R.shift_shares(['C0'])
        self.assertIsNone(R.shift_shares([]))
        d = R.decide(['C0', 'C0', 'A'], [a, b, None], ['s1', 's2', 's3'])
        self.assertEqual(d['spans_with_shifts'], 2)
        self.assertAlmostEqual(d['expected_A'], 3 * 0.5)
        self.assertAlmostEqual(d['shifted_share_N'], 0.5)

    def test_n_star_and_thresholds(self):
        classes = ['A'] * 60 + ['B2'] * 30 + ['C0'] * 64
        shares = [{'C0': 0.8, 'A': 0.1, 'B2': 0.1}] * 154
        systems = [f's{i % 4}' for i in range(154)]
        d = R.decide(classes, shares, systems)
        self.assertEqual((d['threshold_third'], d['threshold_tenth']), (52, 15))
        self.assertAlmostEqual(d['expected_A'], 15.4)
        self.assertEqual(d['scoring'], 'unresolved')                 # 60 - 15.4 < 52 and 60 > 15
        self.assertAlmostEqual(d['N_star'], 64 / 0.8)
        self.assertAlmostEqual(d['E_star'], 154 - 60 - 0 - 80)
        self.assertEqual(d['next'], 'write rules for an exploratory feature probe')
        capped = R.decide(['A'] * 100 + ['C0'] * 54, [{'C0': 0.2}] * 154, systems)
        self.assertEqual(capped['N_star'], 54)                       # capped at 154 - A
        self.assertEqual(capped['scoring'], 'scoring explains a substantial part')

    def test_unassigned_u_and_stability(self):
        classes = ['U'] * 10 + ['B2'] * 5 + ['C0'] * 3
        shares = [{'C0': 1.0}] * 18
        systems = ['a'] * 6 + ['b'] * 6 + ['c'] * 6
        self.assertEqual(R.decide(classes, shares, systems, 'E')['E'], 15)
        self.assertEqual(R.decide(classes, shares, systems, 'N')['N'], 13)
        st = R.stability(classes, shares, systems, classes, shares)
        self.assertIn('without a', st['checks'])
        self.assertFalse(st['stable']['next'])                       # U to N reverses the next step



class Outputs(unittest.TestCase):
    def test_csv_rows_with_different_columns(self):
        import csv, tempfile
        from pathlib import Path
        rows = [{'span': 1, 'cls': 'C2'}, {'span': 2, 'cls': 'B2', 'b2_stage_LAS': 'raster'}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'spans.csv'
            R.write_csv(path, rows)
            with path.open(newline='') as f:
                got = list(csv.DictReader(f))
        self.assertEqual(list(got[0]), ['span', 'cls', 'b2_stage_LAS'])
        self.assertEqual([r['b2_stage_LAS'] for r in got], ['', 'raster'])


if __name__ == '__main__':
    unittest.main()
