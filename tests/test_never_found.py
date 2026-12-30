"""Synthetic tests for the never-found spans study. No file under runs/ is read: every input is built here."""
import contextlib
import csv
import io
import json
import shutil
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import LineString

from subgrid import jepa_wp1
from subgrid import never_found as nf
from subgrid.corridor_data import TO_LL, sha


def way(wid, coords, power='line', nodes=()):
    return {'id': wid, 'power': power, 'line': LineString(coords), 'nodes': set(nodes)}


SPAN = {'way': 1, 'nodes': [101, 102], 'a': [0.0, 0.0], 'b': [300.0, 0.0]}
OWN = way(1, [(-100, 0), (400, 0)], nodes=(101, 102))


def parallel(wid, y, power='line', x=(-100, 400)):
    return way(wid, [(x[0], y), (x[1], y)], power)


def through(wid, angle_deg, point=(150.0, 50.0), half=200.0):
    t = np.radians(angle_deg)
    d = np.array([np.cos(t), np.sin(t)]) * half
    p = np.asarray(point)
    return way(wid, [tuple(p - d), tuple(p + d)])


# ---------- neighbours ----------

class NeighbourTests(unittest.TestCase):
    def test_offsets_14_16_99_101(self):
        cases = {14: 'own', 16: 'neighbour', 99: 'neighbour', 101: 'none', -16: 'neighbour', -14: 'own'}
        for y, kind in cases.items():
            c = nf.corridor(SPAN, [OWN, parallel(2, float(y))])
            with self.subTest(y=y):
                self.assertEqual(2 in c['own_ways'], kind == 'own')
                self.assertEqual(c['neighbours'], int(kind == 'neighbour'))
                self.assertEqual(c['corridor'], 'shared' if kind == 'neighbour' else 'single')
                if kind == 'neighbour':
                    self.assertAlmostEqual(c['outermost_m'], abs(y), places=6)

    def test_angle_19_in_21_out(self):
        self.assertEqual(nf.corridor(SPAN, [OWN, through(2, 19)])['neighbours'], 1)
        self.assertEqual(nf.corridor(SPAN, [OWN, through(2, 21)])['neighbours'], 0)

    def test_direction_ignored(self):
        rev = way(2, [(400, 50), (-100, 50)])
        self.assertEqual(nf.corridor(SPAN, [OWN, rev])['neighbours'], 1)
        self.assertEqual(nf.corridor(SPAN, [OWN, through(3, 180 - 19)])['neighbours'], 1)   # 161 deg = 19 deg
        self.assertEqual(nf.corridor(SPAN, [OWN, through(3, 180 - 21)])['neighbours'], 0)

    def test_offsets_merged_by_15_m_rule_from_last_counted(self):
        ways = [OWN] + [parallel(10 + i, y) for i, y in enumerate((20.0, 30.0, 40.0, 60.0, -50.0, -60.0))]
        c = nf.corridor(SPAN, ways)
        # +side: 20 counted, 30 is 10 m from 20 (merged), 40 is 20 m from 20 (counted), 60 is 20 m from 40.
        # A rule measured from the last line seen would drop 40. -side: 50 counted, 60 merged.
        self.assertEqual(c['counted_offsets'], [-50.0, 20.0, 40.0, 60.0])
        self.assertEqual(c['neighbours'], 4)
        self.assertAlmostEqual(c['outermost_m'], 60.0)
        self.assertEqual(c['neighbour_ways'], [10, 11, 12, 13, 14, 15])     # every way stays in the corridor

    def test_neighbour_ending_before_the_midpoint(self):
        short = parallel(2, 50.0, x=(-100, 140))        # midpoint at x = 150
        self.assertEqual(nf.corridor(SPAN, [OWN, short])['neighbours'], 0)
        self.assertEqual(nf.corridor(SPAN, [OWN, parallel(2, 50.0, x=(-100, 160))])['neighbours'], 1)

    def test_cables_excluded_any_voltage_counts(self):
        self.assertEqual(nf.corridor(SPAN, [OWN, parallel(2, 50.0, power='cable')])['neighbours'], 0)
        self.assertEqual(nf.corridor(SPAN, [OWN, parallel(2, 50.0, power='minor_line')])['neighbours'], 1)

    def test_support_ways_and_clipping(self):
        other = way(5, [(300, 0), (300, 500)], nodes=(102, 999))       # leaves from a support, at right angles
        nb = parallel(6, 50.0, x=(-1000, 1300))
        c = nf.corridor(SPAN, [OWN, other, nb])
        self.assertEqual(c['support_ways'], [1, 5])
        clipped, beside = nf.corridor_geometry(SPAN, [OWN, other, nb], c['neighbour_ways'])
        self.assertAlmostEqual(clipped.length, 300 + 2 * nf.CLIP_M, places=6)
        self.assertAlmostEqual(beside.length, 300, places=6)


# ---------- land cover ----------

def grid(h=100, w=80, top=1000.0):
    return nf.Grid([10.0, 0.0, 0.0, 0.0, -10.0, top], (h, w))


def wc_from(g, fn):
    rows, cols = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    x = (cols + .5) * 10.0
    y = g.t[5] - (rows + .5) * 10.0
    return fn(x, y).astype(np.uint8)


def land(g, wc, span, ways):
    c = nf.corridor(span, ways)
    clipped, _ = nf.corridor_geometry(span, ways, c['neighbour_ways'])
    cells = nf.span_cells(g, span['a'], span['b'], clipped, nf.union([w['line'] for w in ways]))
    return nf.tree_share(cells, wc), cells


SPAN_L = {'way': 1, 'nodes': [1, 2], 'a': [200.0, 500.0], 'b': [500.0, 500.0]}
OWN_L = way(1, [(100, 500), (600, 500)], nodes=(1, 2))


class LandCoverTests(unittest.TestCase):
    def test_wide_shared_clearing_is_not_its_own_flank(self):
        g = grid()
        nb = way(2, [(100, 590), (600, 590)])                       # a second line 90 m away
        wc = wc_from(g, lambda x, y: np.where((y >= 470) & (y <= 620), 30, 10))
        out, cells = land(g, wc, SPAN_L, [OWN_L, nb])
        rows, cols, side, inside = cells['flank']
        y = g.t[5] - (rows + .5) * 10.0
        self.assertTrue((y[side > 0] >= 590 + 60).all())             # nothing inside the shared clearing
        self.assertEqual(out['tree_pos'], 1.0)
        self.assertEqual(out['tree_neg'], 1.0)
        self.assertEqual(out['land_cover'], 'forest')
        # Measured from the axis alone, the + flank would include clearing cells 60-120 m out.
        self.assertTrue((wc[(g.t[5] - (np.mgrid[0:100, 0:80][0] + .5) * 10.0 > 560)
                            & (g.t[5] - (np.mgrid[0:100, 0:80][0] + .5) * 10.0 < 620)] == 30).all())

    def test_nodata_left_out(self):
        g = grid()
        wc = wc_from(g, lambda x, y: np.where((y > 560) & (y < 590), 0, 10))     # a third of the + flank
        out, _ = land(g, wc, SPAN_L, [OWN_L])
        self.assertEqual(out['tree_pos'], 1.0)
        self.assertLess(out['flank_cells_pos'], out['flank_expected_pos'])
        self.assertTrue(out['enough_pos'] and out['sides_used'] == 'pos+neg' and not out['one_side_flag'])
        wc2 = wc_from(g, lambda x, y: np.where((y > 560) & (y < 640), 0, 10))    # most of the + flank
        out2, _ = land(g, wc2, SPAN_L, [OWN_L])
        self.assertFalse(out2['enough_pos'])
        self.assertEqual(out2['sides_used'], 'neg')
        self.assertTrue(out2['one_side_flag'])
        self.assertEqual(out2['tree_share'], out2['tree_neg'])

    def test_one_side_off_the_grid(self):
        g = grid()
        span = {'way': 1, 'nodes': [1, 2], 'a': [200.0, 960.0], 'b': [500.0, 960.0]}
        own = way(1, [(100, 960), (600, 960)], nodes=(1, 2))
        wc = wc_from(g, lambda x, y: np.where(y < 920, 30, 10))
        out, _ = land(g, wc, span, [own])
        self.assertGreater(out['flank_expected_pos'], 0)
        self.assertEqual(out['flank_cells_pos'], 0)
        self.assertTrue(out['one_side_flag'])
        self.assertEqual(out['sides_used'], 'neg')
        self.assertEqual(out['tree_share'], 0.0)
        self.assertEqual(out['land_cover'], 'open')
        self.assertIsNone(out['one_sided'])

    def test_one_sided_flag(self):
        g = grid()
        out, _ = land(g, wc_from(g, lambda x, y: np.where(y > 500, 10, 30)), SPAN_L, [OWN_L])
        self.assertTrue(out['one_sided'])
        self.assertEqual(out['tree_share'], 0.5)
        self.assertEqual(out['land_cover'], 'forest')
        out, _ = land(g, wc_from(g, lambda x, y: np.full_like(x, 10)), SPAN_L, [OWN_L])
        self.assertFalse(out['one_sided'])

    def test_land_cover_classes(self):
        self.assertEqual([nf.land_context(v) for v in (0.5, 0.49, 0.2, 0.19)], ['forest', 'mixed', 'mixed', 'open'])


# ---------- backgrounds ----------

class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.g = nf.Grid([10.0, 0.0, 0.0, 0.0, -10.0, 2000.0], (200, 80))
        self.valid = np.ones((200, 80), bool)
        self.span = {'way': 1, 'nodes': [1, 2], 'a': [200.0, 1000.0], 'b': [500.0, 1000.0]}
        self.own = way(1, [(100, 1000), (600, 1000)], nodes=(1, 2))

    def kept(self, ways, beside=None):
        c = nf.corridor(self.span, ways)
        _, b = nf.corridor_geometry(self.span, ways, c['neighbour_ways'])
        power = nf.union([w['line'] for w in ways])
        return {x['offset']: x for x in nf.background_copies(self.span, b if beside is None else beside, self.g,
                                                             self.valid, power)}

    def test_moved_neighbours_must_also_be_clear(self):
        ways = [self.own, way(2, [(100, 1080), (600, 1080)]), way(3, [(0, 1460), (800, 1460)])]
        k = self.kept(ways)
        self.assertFalse(k[300.0]['kept'])                 # moved neighbour at 1380, 80 m from the line at 1460
        self.assertIn('100 m', k[300.0]['reason'])
        self.assertTrue(k[-300.0]['kept'])
        self.assertTrue(self.kept(ways, beside=nf.empty())[300.0]['kept'])     # the axis alone would pass

    def test_cables_block_a_copy(self):
        k = self.kept([self.own, way(4, [(0, 670), (800, 670)], power='cable')])
        self.assertEqual([k[o]['kept'] for o in (-300.0, -400.0, -500.0)], [False, False, True])
        self.assertTrue(all(k[o]['kept'] for o in (300.0, 400.0, 500.0)))

    def test_positions_must_be_valid(self):
        r, c, _ = nf.v4.xy_to_rc(np.array([[350.0, 1500.0]]), self.g.t, self.g.shape)
        self.valid[r[0], c[0]] = False                     # the midpoint of the +500 copy
        k = self.kept([self.own])
        self.assertFalse(k[500.0]['kept'])
        self.assertIn('valid', k[500.0]['reason'])
        self.assertEqual(sum(x['kept'] for x in k.values()), 5)

    def test_fewer_than_20_copies_not_assessed(self):
        auc, per = nf.within_area_auc([('A', 1.0)], [('A', 0.0)] * 19)
        self.assertIsNone(auc)
        self.assertEqual(per, {})
        auc, per = nf.within_area_auc([('A', 1.0)], [('A', 0.0)] * 20)
        self.assertEqual(auc, 1.0)
        spans = [{'group': 'G1', 'never_found': True, 'area': 'A'}]
        self.assertEqual(nf.not_assessed_share(spans, {'A': 19})['G1']['not_assessed'], 1)
        self.assertEqual(nf.not_assessed_share(spans, {'A': 20})['G1']['not_assessed'], 0)

    def test_one_quarter_stop_rule(self):
        def spans(bad):
            return ([{'group': 'G1', 'never_found': True, 'area': 'bad'}] * bad
                    + [{'group': 'G1', 'never_found': True, 'area': 'ok'}] * (8 - bad)
                    + [{'group': 'G1', 'never_found': False, 'area': 'bad'}] * 5     # found spans do not count
                    + [{'group': 'G2', 'never_found': True, 'area': 'ok'}] * 4)
        kept = {'bad': 3, 'ok': 40}
        self.assertFalse(nf.not_assessed_share(spans(2), kept)['G1']['stop'])     # exactly a quarter
        self.assertTrue(nf.not_assessed_share(spans(3), kept)['G1']['stop'])
        self.assertFalse(nf.not_assessed_share(spans(3), kept)['G2']['stop'])


# ---------- raw items for the statistics ----------

def peaks(disc=(0.1, 0.1, 0.1), outer=(np.nan,) * 3, other=(np.inf,) * 3):
    return {'disc': list(disc), 'outer': list(outer), 'other_power_m': list(other)}


def image(con, nc=30, nf_=60):
    return {'n_centre': nc, 'n_flank': nf_, 'contrast': list(con)}


def item(key, area='A', system='train/S0', group='G2', never=True, comp=2, scene=(0, 0, 0, 0), median=None,
         maps=None, corridor='single', land_cover='forest'):
    return {'key': key, 'area': area, 'system_key': system, 'group': group, 'never_found': never, 'component': comp,
            'corridor': corridor, 'land_cover': land_cover, 'one_sided': False, 'one_side_flag': False,
            'image': {'scene': image(scene), 'median': image(scene if median is None else median)},
            'maps': maps or {'A0_s0': peaks()}}


def copy(source, k, area='A', system='train/S0', comp=2, scene=(0, 0, 0, 0), median=None, maps=None):
    return {'id': f'{source}@{k}', 'source': source, 'area': area, 'offset': k, 'system_key': system,
            'component': comp, 'image': {'scene': image(scene), 'median': image(scene if median is None else median)},
            'maps': maps or {'A0_s0': peaks()}}


# ---------- image score ----------

class ImageScoreTests(unittest.TestCase):
    def pool(self, rng, n_spans=12, per=4, scale=0.01, area='A'):
        spans = [item(f'{area}{i}', area=area) for i in range(n_spans)]
        copies = [copy(s['key'], k, area=area, scene=rng.normal(0, scale, 4)) for s in spans for k in range(per)]
        return spans, copies

    def test_planted_corridor_scores_high_brighter_or_darker(self):
        rng = np.random.default_rng(1)
        for sign in (1, -1):
            spans, copies = self.pool(rng)
            for s in spans:
                s['image']['scene']['contrast'] = list(sign * 0.08 + rng.normal(0, 0.01, 4))
            ss, cs = nf.image_scores(spans, copies, 'scene')
            auc, _ = nf.within_area_auc([('A', ss[s['key']]) for s in spans], [('A', cs[c['id']]) for c in copies])
            with self.subTest(sign=sign):
                self.assertGreater(auc, 0.95)

    def test_planted_corridor_raster_contrast(self):
        g = grid()
        rng = np.random.default_rng(2)
        img = rng.normal(0.05, 0.002, (4, 100, 80))
        y = g.t[5] - (np.arange(100) + .5) * 10.0
        img[:, np.abs(y - 500) <= 15, :] += 0.03                    # a brighter strip along the axis
        img[:, 0, :] = np.nan                                       # invalid cells never enter
        cells = nf.span_cells(g, SPAN_L['a'], SPAN_L['b'], nf.empty(), OWN_L['line'])
        rec = nf.contrast(img, cells)
        self.assertGreaterEqual(rec['n_centre'], nf.MIN_CENTRE)
        self.assertGreaterEqual(rec['n_flank'], nf.MIN_FLANK)
        self.assertTrue(all(abs(c - 0.03) < 0.003 for c in rec['contrast']))
        rec = nf.contrast(-img, cells)
        self.assertTrue(all(abs(c + 0.03) < 0.003 for c in rec['contrast']))

    def test_no_corridor_auc_near_half(self):
        rng = np.random.default_rng(3)
        spans, copies = self.pool(rng, n_spans=200, per=3)
        for s in spans:
            s['image']['scene']['contrast'] = list(rng.normal(0, 0.01, 4))
        ss, cs = nf.image_scores(spans, copies, 'scene')
        auc, _ = nf.within_area_auc([('A', ss[s['key']]) for s in spans], [('A', cs[c['id']]) for c in copies])
        self.assertAlmostEqual(auc, 0.5, delta=0.05)

    def test_own_copies_left_out(self):
        rng = np.random.default_rng(4)
        others = [copy(f'o{i}', 0, scene=rng.normal(0, 0.01, 4)) for i in range(10)]
        own = [copy('S', k, scene=(5.0, 5.0, 5.0, 5.0)) for k in range(5)]
        s = item('S', scene=(0.02, 0.0, -0.01, 0.03))
        ss, _ = nf.image_scores([s], others + own, 'scene')
        ref = np.array([c['image']['scene']['contrast'] for c in others])
        med = np.median(ref, 0)
        mad = np.median(np.abs(ref - med), 0)
        z = (np.array(s['image']['scene']['contrast']) - med) / (1.4826 * mad)
        self.assertAlmostEqual(ss['S'], float((z ** 2).sum()), places=9)
        # A copy is scored without the other copies of its own source span.
        _, cs = nf.image_scores([s], others + own, 'scene')
        self.assertIsNotNone(cs['S@0'])
        # Nine other copies are too few, however many own copies there are.
        ss, _ = nf.image_scores([s], others[:9] + own, 'scene')
        self.assertIsNone(ss['S'])

    def test_zero_mad_and_too_few_cells(self):
        flat = [copy(f'o{i}', 0, scene=(0.01, 0.02, 0.03, 0.04)) for i in range(12)]
        ss, _ = nf.image_scores([item('S', scene=(0.1, 0.1, 0.1, 0.1))], flat, 'scene')
        self.assertIsNone(ss['S'])
        rng = np.random.default_rng(5)
        pool = [copy(f'o{i}', 0, scene=rng.normal(0, 0.01, 4)) for i in range(12)]
        few = item('S')
        few['image']['scene']['n_centre'] = 9
        self.assertIsNone(nf.image_scores([few], pool, 'scene')[0]['S'])
        few['image']['scene'].update(n_centre=10, n_flank=19)
        self.assertIsNone(nf.image_scores([few], pool, 'scene')[0]['S'])
        few['image']['scene']['n_flank'] = 20
        self.assertIsNotNone(nf.image_scores([few], pool, 'scene')[0]['S'])

    def test_question_1_rules_and_check(self):
        self.assertEqual(nf.answer_q1([0.71, 0.4]), 'yes')
        self.assertEqual(nf.answer_q1([0.60, 0.55]), 'no')
        self.assertEqual(nf.answer_q1([0.60, None]), 'unclear')
        self.assertEqual(nf.answer_q1([0.65, 0.5]), 'unclear')
        self.assertEqual(nf.answer_q1([None, None]), 'not assessed')


# ---------- AUC ----------

class AucTests(unittest.TestCase):
    def test_ties_count_half(self):
        auc, _ = nf.within_area_auc([('A', 1.0), ('A', 2.0)], [('A', 1.0)] * 20)
        self.assertAlmostEqual(auc, 0.75)

    def test_area_weights(self):
        spans = [('A', 1.0)] * 3 + [('B', 0.0)]
        copies = [('A', 0.5)] * 20 + [('B', 0.5)] * 20
        auc, per = nf.within_area_auc(spans, copies)
        self.assertAlmostEqual(auc, 0.75)
        self.assertEqual((per['A']['spans'], per['B']['spans']), (3, 1))

    def test_only_same_area_comparisons(self):
        spans = [('A', 0.5), ('B', 0.95)]
        copies = [('A', 0.4)] * 20 + [('B', 0.9)] * 20
        auc, _ = nf.within_area_auc(spans, copies)
        self.assertEqual(auc, 1.0)                    # pooled over areas, 0.5 would lose to every B copy
        auc, per = nf.within_area_auc(spans + [('C', 1.0)], copies)
        self.assertNotIn('C', per)                    # an area with no copies is not assessed

    def test_answer_thresholds(self):
        self.assertEqual([nf.answer_auc(v) for v in (0.70, 0.69, 0.61, 0.60, None)],
                         ['yes', 'unclear', 'unclear', 'no', 'not assessed'])
        self.assertEqual([nf.answer_off(v) for v in (0.20, 0.15, 0.10, None)],
                         ['yes', 'unclear', 'no', 'not assessed'])


# ---------- off-axis ----------

class OffAxisTests(unittest.TestCase):
    def test_rule(self):
        self.assertFalse(nf.off_axis(peaks((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))))      # on the line
        self.assertTrue(nf.off_axis(peaks((0.5, 0.1, 0.5), (0.0, 0.6, 0.0))))       # beside it
        self.assertTrue(nf.off_axis(peaks((0.1, 0.1, 0.1), (0.6, 0.6, 0.6))))
        self.assertFalse(nf.off_axis(peaks((0.5, 0.5, 0.5), (0.6, 0.6, 0.6))))      # at both
        self.assertFalse(nf.off_axis(peaks((0.1, 0.1, 0.1), (0.1, 0.1, 0.1))))      # no response
        self.assertFalse(nf.off_axis(peaks((0.5, 0.1, 0.5), (np.nan, np.nan, np.nan))))
        self.assertFalse(nf.off_axis(peaks((0.5, 0.1, 0.5), (0.6, 0.3, 0.6))))      # midpoint reaches neither

    def map_case(self, ridge_y):
        g = nf.Grid([10.0, 0.0, 0.0, 0.0, -10.0, 1000.0], (100, 80))
        p = np.full((100, 80), 0.05)
        y = g.t[5] - (np.arange(100) + .5) * 10.0
        for yy in ridge_y:
            p[np.abs(y - yy) <= 5, :] = 0.8
        xy = nf.cell_centres(p.shape, g.t)
        z = nf.zones(xy, SPAN_L['a'], SPAN_L['b'], 0.0)
        other = way(9, [(0, 580), (800, 580)])['line']
        return nf.peaks(p, xy, SPAN_L['a'], SPAN_L['b'], 0.0, z, other)

    def test_peaks_on_the_line_beside_both_none(self):
        on, beside, both, none = (self.map_case(r) for r in ([500], [580], [500, 580], []))
        self.assertFalse(nf.off_axis(on))
        self.assertTrue(nf.off_axis(beside))
        self.assertEqual(beside['disc'], [0.05] * 3)
        self.assertEqual(beside['outer'], [0.8] * 3)
        self.assertTrue(all(d <= nf.OTHER_POWER_M for d in beside['other_power_m']))
        self.assertFalse(nf.off_axis(both))
        self.assertFalse(nf.off_axis(none))
        far = self.map_case([660])                     # 160 m out: beyond the outer zone
        self.assertEqual(far['outer'], [0.05] * 3)

    def test_outer_zone_is_within_15_m_of_the_normal(self):
        g = nf.Grid([10.0, 0.0, 0.0, 0.0, -10.0, 1000.0], (100, 80))
        p = np.full((100, 80), 0.05)
        xy = nf.cell_centres(p.shape, g.t)
        r, c, _ = nf.v4.xy_to_rc(np.array([[350.0 + 25, 580.0]]), g.t, g.shape)     # 25 m along from the midpoint
        p[r[0], c[0]] = 0.9
        z = nf.zones(xy, SPAN_L['a'], SPAN_L['b'], 0.0)
        out = nf.peaks(p, xy, SPAN_L['a'], SPAN_L['b'], 0.0, z)
        self.assertEqual(out['outer'][1], 0.05)


# ---------- stability ----------

def q2_world(base_hi=0.95, base_lo=0.65, n=10):
    """One area, two systems of never-found spans with weakest peaks base_hi and base_lo; copies spread 0-1 and
    shared round-robin between the systems' spans."""
    spans = ([item(f'h{i}', system='train/S1', maps={'A0_s0': peaks((base_hi,) * 3)}) for i in range(n)]
             + [item(f'l{i}', system='train/S2', comp=3, maps={'A0_s0': peaks((base_lo,) * 3)}) for i in range(n)])
    for s in spans:
        s['component'] = 2 if s['system_key'] == 'train/S1' else 3
    vals = np.linspace(0, 1, 3 * len(spans))
    copies = [copy(spans[i % len(spans)]['key'], i, system=spans[i % len(spans)]['system_key'],
                   comp=spans[i % len(spans)]['component'], maps={'A0_s0': peaks((v,) * 3)})
              for i, v in enumerate(vals)]
    return spans, copies


class StabilityTests(unittest.TestCase):
    def test_omitting_a_system_drops_its_copies(self):
        spans, copies = q2_world()
        sp, cp = nf.omit(spans, copies, ('system', 'train/S1'))
        self.assertTrue(all(s['system_key'] == 'train/S2' for s in sp))
        self.assertEqual({c['source'] for c in cp}, {s['key'] for s in sp})
        self.assertEqual(len(cp), 30)
        m = nf.measures(sp, cp, lambda s: s['never_found'])
        self.assertEqual(m['q2']['areas']['A']['copies'], 30)            # the 20-copy test uses what is left
        sp, cp = nf.omit(spans, copies, ('component', 3))
        self.assertTrue(all(s['component'] == 2 for s in sp) and all(c['component'] == 2 for c in cp))

    def test_change_to_unclear_is_unstable(self):
        spans, copies = q2_world()
        base = nf.measures(spans, copies, lambda s: s['group'] == 'G2' and s['never_found'])
        self.assertEqual(base['q2']['answer'], 'yes')
        st = nf.stability(spans, copies, 'G2', nf.answers(base))
        self.assertEqual(st['q2']['omissions']['system train/S1'], 'unclear')
        self.assertEqual(st['q2']['omissions']['system train/S2'], 'yes')
        self.assertEqual(st['q2']['status'], 'unstable')
        self.assertIn('component 3', st['q2']['omissions'])               # components are omitted in G2 too

    def test_fewer_than_ten_left_is_not_possible(self):
        spans, copies = q2_world(n=9)
        base = nf.measures(spans, copies, lambda s: s['never_found'])
        st = nf.stability(spans, copies, 'G2', nf.answers(base))
        self.assertEqual(st['q2']['omissions']['system train/S1'], 'not possible')
        self.assertNotEqual(st['q2']['status'], 'stable')

    def test_g1_omits_systems_only(self):
        spans, copies = q2_world()
        for s in spans:
            s['group'] = 'G1'
        st = nf.stability(spans, copies, 'G1', nf.answers(nf.measures(spans, copies, lambda s: s['never_found'])))
        self.assertEqual(sorted(st['q2']['omissions']), ['system train/S1', 'system train/S2'])

    def test_settings_need_ten_spans_from_two_systems(self):
        spans, copies = q2_world()
        out = nf.by_setting(spans, copies)
        self.assertEqual(out['G2']['single']['q2']['answer'], 'yes')      # 20 spans from two systems
        self.assertIsNone(out['G2']['shared']['q2']['answer'])
        for s in spans:
            s['system_key'] = 'train/S1'
        self.assertIsNone(nf.by_setting(spans, copies)['G2']['single']['q2']['answer'])


# ---------- photo sample ----------

def population(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for g, systems in (('G1', 11), ('G2', 8)):
        for k in range(systems):
            for i in range(4):
                x = float(rng.uniform(500000, 700000))
                out.append({'key': f'{g}-{k}-{i}', 'group': g, 'never_found': i < 3, 'partition': 'train',
                            'area': f'dev_{k:02d}', 'pair': f'{k}{i}-{k}{i + 1}', 'system_key': f'train/S{k}',
                            'a': [x, 6450000.0], 'b': [x + 300, 6450000.0]})
    return out


class PhotoSampleTests(unittest.TestCase):
    def test_same_each_time_ten_per_group_spread_over_systems(self):
        pop = population()
        a = nf.photo_sample(pop)
        b = nf.photo_sample(list(reversed(pop)))
        self.assertEqual(a, b)
        for g, systems in (('G1', 11), ('G2', 8)):
            rows = [r for r in a if r['group'] == g]
            self.assertEqual(len(rows), 10)
            per = {s: sum(r['system'] == s for r in rows) for s in {r['system'] for r in rows}}
            self.assertEqual(len(per), min(10, systems))
            self.assertLessEqual(max(per.values()), 2)
            keys = {(r['area'], r['pair']) for r in rows}
            self.assertEqual(len(keys), 10)
            never = {(s['area'], s['pair']) for s in pop if s['group'] == g and s['never_found']}
            self.assertTrue(keys <= never)

    def test_coordinates_in_both_systems(self):
        r = nf.photo_sample(population())[0]
        lon, lat = TO_LL(r['mid_x_3301'], r['mid_y_3301'])
        self.assertAlmostEqual(lon, r['mid_lon'], places=6)
        self.assertAlmostEqual(lat, r['mid_lat'], places=6)
        self.assertTrue(21 < r['a_lon'] < 29 and 57 < r['a_lat'] < 60)

    def test_photo_stop_rules(self):
        sample = [{'sample_id': f'G1-{i:02d}', 'group': 'G1'} for i in range(10)]

        def rec(vals):
            return {s['sample_id']: {'line_present': v} for s, v in zip(sample, vals)}
        self.assertTrue(nf.photo_stop(rec(['no'] * 3 + ['yes'] * 7), sample)['G1']['stop'])
        d = nf.photo_stop(rec(['no', 'no', 'unsure'] + ['yes'] * 7), sample)['G1']
        self.assertFalse(d['stop'])
        self.assertTrue(d['user_decides'])
        d = nf.photo_stop(rec(['no', 'unsure'] + ['yes'] * 8), sample)['G1']
        self.assertFalse(d['stop'] or d['user_decides'])


# ---------- a synthetic data root ----------

X0, TOP, H, W = 540000.0, 6590000.0, 140, 100
AREAS = {   # id: partition, component, system, kind, found span indices
    'dev_01': ('train', 1, 'S0', 'plain', {0}),
    'dev_02': ('train', 2, 'S1', 'shared', {0, 1}),
    'dev_07': ('inner_val', 5, 'S0', 'plain', {3}),
}
OUTER = 'dev_16'


def build_root(root):
    """Every input the three commands read, under root, with the layout of the real runs/ directory."""
    import rasterio
    from rasterio.transform import Affine
    rng = np.random.default_rng(0)
    reg, wp0_areas, caches, comps, spans_rows = [], {}, {}, [], []
    nid, wid = 1000, 1
    maps = {p: {} for p in nf.PARTS}
    archive, median = {}, {}
    for k, (aid, (part, comp, system, kind, found)) in enumerate(AREAS.items()):
        d = root / 'runs' / 'areas' / aid
        (d / 'osm').mkdir(parents=True)
        x0 = X0 + k * 5000
        t = [10.0, 0.0, x0, 0.0, -10.0, TOP]
        reg.append({'aoi_id': aid, 'dir': f'runs/areas/{aid}', 'transform': t, 'shape': [H, W], 'crs': 'EPSG:3301',
                    'split': 'dev'})
        yl = TOP - 700.0
        towers = [(x0 + 100 + 200 * i, yl) for i in range(5)]
        elements, node_ids = [], []
        for x, y in towers:
            lon, lat = TO_LL(x, y)
            elements.append({'type': 'node', 'id': nid, 'lon': lon, 'lat': lat, 'tags': {'power': 'tower'}})
            node_ids.append(nid)
            nid += 1

        def add_way(coords, tags):
            nonlocal nid, wid
            ids = []
            for x, y in coords:
                lon, lat = TO_LL(x, y)
                elements.append({'type': 'node', 'id': nid, 'lon': lon, 'lat': lat})
                ids.append(nid)
                nid += 1
            elements.append({'type': 'way', 'id': wid, 'nodes': ids, 'tags': tags})
            wid += 1
        line_id = wid
        elements.append({'type': 'way', 'id': wid, 'nodes': node_ids, 'tags': {'power': 'line', 'voltage': '110000'}})
        wid += 1
        if kind == 'shared':
            add_way([(x0, yl + 50), (x0 + 1000, yl + 50)], {'power': 'minor_line', 'voltage': '10000'})
            add_way([(x0, yl - 560), (x0 + 1000, yl - 560)], {'power': 'cable'})
        (d / 'osm' / 'overpass_power.json').write_text(json.dumps({'elements': elements}))
        spans = []
        for i in range(4):
            a, b = towers[i], towers[i + 1]
            spans.append({'way': line_id, 'nodes': [node_ids[i], node_ids[i + 1]], 'kv': 110.0, 'm': 200.0,
                          'a': list(a), 'b': list(b), 'stratum': 'short'})
        valid = np.ones((H, W), bool)
        valid[:5, :5] = False
        rows = np.arange(H)
        y = TOP - (rows + .5) * 10.0
        strip = np.abs(y - yl) <= 15
        # WorldCover: forest with a 60 m clearing.
        wc = np.full((H, W), 10, np.uint8)
        wc[np.abs(y - yl) <= 30, :] = 30
        wc[-3:, :] = 0
        prof = dict(driver='GTiff', height=H, width=W, crs='EPSG:3301', transform=Affine(*t[:6]))
        with rasterio.open(d / 'worldcover.tif', 'w', count=1, dtype='uint8', nodata=0, **prof) as dst:
            dst.write(wc, 1)
        dn = (1500 + rng.normal(0, 40, (4, H, W))).astype(np.uint16)
        dn[:, strip, :] += 300
        with rasterio.open(d / 's2.tif', 'w', count=4, dtype='uint16', **prof) as dst:
            dst.write(dn)
            for j, bnd in enumerate(('B02', 'B03', 'B04', 'B08'), 1):
                dst.set_band_description(j, bnd)
        scl = np.full((H, W), 4, np.uint8)
        scl[:5, :5] = 9
        with rasterio.open(d / 'SCL.tif', 'w', count=1, dtype='uint8', **prof) as dst:
            dst.write(scl, 1)
        (d / 'manifest.json').write_text(json.dumps({'layers': {'sentinel2': {'boa_offset': -1000}}}))
        med = ((dn.astype(np.float64) - 1000) / 10000).astype(np.float32)
        med[:, ~valid] = np.nan
        median[aid] = med
        p = np.clip(0.1 + rng.normal(0, 0.03, (H, W)), 0, 1)
        p[strip, :] = 0.7 if kind == 'plain' else 0.3
        p[np.abs(y - (yl + 80)) <= 5, :] = 0.6
        p[~valid] = np.nan
        maps[part][aid] = p.astype(np.float32)
        archive[aid] = p.astype(np.float32)
        cache = root / nf.CACHE / f'{aid}.npz'
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, valid=valid, X3=np.zeros((2, 2)), transform=np.array(t))
        caches[aid] = sha(cache)
        wp0_areas[aid] = {'spans': spans, 'inputs_sha256': {n: sha(d / n) for n in ('s2.tif', 'SCL.tif')} |
                          {'osm/overpass_power.json': sha(d / 'osm' / 'overpass_power.json')}}
        comps.append({'component': comp, 'areas': [aid], 'partition': part})
        for i, s in enumerate(spans):
            pair = '-'.join(map(str, sorted(s['nodes'])))
            for mp in ('A0_s0', 'D2_s0'):
                spans_rows.append({'partition': part, 'map': mp, 'area': aid, 'way': line_id, 'pair': pair,
                                   'stratum': 'short', 'component': comp, 'system': system,
                                   'all': int(i in found and mp == 'A0_s0')})
    # The outer area: listed in WP0 and the archive, never on disk.
    reg.append({'aoi_id': OUTER, 'dir': 'runs/areas/missing', 'transform': [10, 0, 0, 0, -10, 0], 'shape': [3, 3],
                'crs': 'EPSG:3301', 'split': 'dev'})
    wp0_areas[OUTER] = {'spans': [{'way': 999, 'nodes': [1, 2], 'kv': 330, 'm': 1, 'a': [0, 0], 'b': [1, 1],
                                   'stratum': 'short'}], 'inputs_sha256': {}}
    comps.append({'component': 7, 'areas': [OUTER], 'partition': 'outer'})
    archive[OUTER] = np.full((3, 3), 0.99, np.float32)

    def put(rel, write):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        write(p)
        return sha(p)
    put(nf.REGISTRY, lambda p: p.write_text(json.dumps({'aois': reg})))
    put(nf.WP0, lambda p: p.write_text(json.dumps({
        'registry_sha256': sha(root / nf.REGISTRY),
        'partition_of_area': {**{a: v[0] for a, v in AREAS.items()}, OUTER: 'outer'},
        'components': comps, 'areas': wp0_areas})))
    put(nf.REFIT, lambda p: p.write_text(json.dumps({
        'wp0_manifest_sha256': sha(root / nf.WP0), 'cache_sha256': caches,
        'train_oof_fold': {'dev_01': 0, 'dev_02': 1, 'dev_03': 1}})))

    def spans_csv(p):
        with p.open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(spans_rows[0]))
            w.writeheader()
            w.writerows(spans_rows)
    digest = put(f'{nf.SCORE}/spans.csv', spans_csv)
    put(f'{nf.SCORE}/score.json', lambda p: p.write_text(json.dumps({'outputs_sha256': {'spans.csv': digest}})))
    for part in nf.PARTS:
        put(nf.A0[part], lambda p: np.savez_compressed(p, **maps[part]))
    seeds = {}
    for s in nf.SEEDS[1:]:
        for part in nf.PARTS:
            shifted = {a: np.where(np.isfinite(v), np.clip(v + 0.01 * s, 0, 1), np.nan).astype(np.float32)
                       for a, v in maps[part].items()}
            seeds[f'A0_s{s}_{part}.npz'] = put(f'{nf.FITS}/A0_s{s}_{part}.npz',
                                               lambda p: np.savez_compressed(p, **shifted))
    put(f'{nf.FITS}/fits.json', lambda p: p.write_text(json.dumps({'maps_sha256': seeds})))
    md = put(f'{nf.FEATURES}/median.npz', lambda p: np.savez_compressed(p, **median))
    put(f'{nf.FEATURES}/result.json', lambda p: p.write_text(json.dumps({'files_sha256': {'median.npz': md}})))
    put(nf.ARCHIVE, lambda p: np.savez_compressed(p, **archive))
    return nf.Config(root=root, pins={}, expect=None)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def fill_photo(prep, path, values=None):
    with (prep / 'never-found-photo-check-template.csv').open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    for i, r in enumerate(rows):
        r.update(line_present=(values or {}).get(i, 'yes'), clearing_visible='yes', several_lines='no',
                 photo_year='2025', note='')
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


_OPENED = {'on': False, 'paths': []}


def _record(event, args):
    if _OPENED['on'] and event == 'open' and args and isinstance(args[0], (str, bytes)):
        _OPENED['paths'].append(str(args[0]))


sys.addaudithook(_record)


class SyntheticRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cfg = build_root(cls.root)
        cls.prep = cls.root / 'runs' / 'never-found-x' / 'prepare'
        _OPENED.update(on=True, paths=[])
        import rasterio
        cls.raster_opened = []
        original = rasterio.open

        def spy(fp, *a, **k):
            cls.raster_opened.append(str(fp))
            return original(fp, *a, **k)
        keys = []
        npz_get = np.lib.npyio.NpzFile.__getitem__

        def key_spy(self, key):
            keys.append((Path(self.fid.name).name if hasattr(self.fid, 'name') else '?', key))
            return npz_get(self, key)
        with quiet(), patch('rasterio.open', spy), patch.object(np.lib.npyio.NpzFile, '__getitem__', key_spy):
            cls.stop = nf.prepare(cls.prep, cls.cfg)
        _OPENED['on'] = False
        cls.prepare_opened = list(_OPENED['paths'])
        cls.prepare_keys = keys
        cls.photo = cls.root / 'photo.csv'
        fill_photo(cls.prep, cls.photo)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_measure(self, name):
        """A fresh freeze and measure in their own folders."""
        frz = self.root / 'runs' / 'never-found-x' / f'freeze-{name}'
        out = self.root / 'runs' / 'never-found-x' / f'measure-{name}'
        with quiet(), patch.object(nf, 'uncommitted', return_value=''):
            nf.freeze(self.prep, self.photo, frz, self.cfg)
        return frz, out

    # prepare

    def test_prepare_outputs(self):
        with (self.prep / 'settings.csv').open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 12)
        by = {r['area']: r for r in rows}
        self.assertEqual(by['dev_02']['corridor'], 'shared')
        self.assertEqual(by['dev_01']['corridor'], 'single')
        self.assertEqual({r['land_cover'] for r in rows}, {'forest'})
        with (self.prep / 'areas.csv').open() as fh:
            kept = {r['area']: int(r['copies_kept']) for r in csv.DictReader(fh)}
        self.assertEqual(kept, {'dev_01': 24, 'dev_02': 20, 'dev_07': 24})     # the cable removes one copy a span
        self.assertEqual(sum(r['group'] == 'G1' for r in rows), 4)
        self.assertFalse(any(d['stop'] for d in self.stop.values()))
        self.assertEqual(len(list((self.prep / 'figures').glob('*.png'))), 3)
        rec = json.loads((self.prep / 'prepare.json').read_text())
        for f, h in rec['outputs_sha256'].items():
            self.assertEqual(sha(self.prep / f), h)
        self.assertNotIn(OUTER, rec['copies_kept']['by_area'])

    def test_prepare_opens_no_band_and_no_map(self):
        names = {Path(p).name for p in self.prepare_opened + self.raster_opened}
        for bad in ('s2.tif', 'SCL.tif', 'median.npz', 'P_v4.npz', 'P_v4_train_oof.npz', 'P_v4_inner_val.npz',
                    'A0_s1_train.npz', 'fits.json', 'result.json'):
            self.assertNotIn(bad, names)
        self.assertIn('worldcover.tif', names)
        self.assertFalse(any('areas/missing' in p for p in self.prepare_opened))     # the outer area
        cache_keys = {k for f, k in self.prepare_keys if f.startswith('dev_')}
        self.assertEqual(cache_keys, {'valid'})                                     # nothing else from the cache

    def test_guard_refuses_bands_and_maps(self):
        cfg = self.cfg
        entry = dict(json.loads((self.root / nf.REGISTRY).read_text())['aois'][0])
        entry['dir'] = str(self.root / entry['dir'])
        with nf.forbid(nf.prepare_check(cfg)):
            with self.assertRaises(PermissionError):
                jepa_wp1.reflectance(entry)
            with self.assertRaises(PermissionError):
                np.load(cfg.path(f'{nf.FEATURES}/median.npz'))
            for rel in list(cfg.maps().values()) + [nf.ARCHIVE]:
                with self.assertRaises(PermissionError):
                    np.load(cfg.path(rel))
            with self.assertRaises(PermissionError):
                cfg.path(nf.A0['train']).read_bytes()            # not even hashed
        self.assertEqual(np.load(cfg.path(f'{nf.FEATURES}/median.npz')).files, ['dev_01', 'dev_02', 'dev_07'])

    def test_prepare_refuses_a_changed_pin(self):
        cfg = nf.Config(root=self.root, pins={f'{nf.SCORE}/spans.csv': 'deadbeef'}, expect=None)
        with quiet(), self.assertRaises(SystemExit):
            nf.prepare(self.root / 'runs' / 'never-found-x' / 'prepare-pin', cfg)

    # freeze

    def test_freeze_refusals(self):
        out = self.root / 'runs' / 'never-found-x' / 'freeze-refused'
        with quiet(), patch.object(nf, 'uncommitted', return_value=' M subgrid/never_found.py'):
            with self.assertRaisesRegex(SystemExit, 'Commit'):
                nf.freeze(self.prep, self.photo, out, self.cfg)
        blank = self.root / 'blank.csv'
        shutil.copy(self.prep / 'never-found-photo-check-template.csv', blank)
        with quiet(), patch.object(nf, 'uncommitted', return_value=''):
            with self.assertRaisesRegex(SystemExit, 'Incomplete photo record'):
                nf.freeze(self.prep, blank, out, self.cfg)
            with self.assertRaisesRegex(SystemExit, 'No photo record'):
                nf.freeze(self.prep, self.root / 'none.csv', out, self.cfg)
            three = self.root / 'three.csv'
            fill_photo(self.prep, three, {3: 'no', 4: 'no', 5: 'no'})         # rows 3-7 are G2
            with self.assertRaisesRegex(SystemExit, 'Photo stop rule'):
                nf.freeze(self.prep, three, out, self.cfg)
            unsure = self.root / 'unsure.csv'
            fill_photo(self.prep, unsure, {3: 'no', 4: 'no', 5: 'unsure'})
            with self.assertRaisesRegex(SystemExit, 'user decides'):
                nf.freeze(self.prep, unsure, out, self.cfg)
            rec = nf.freeze(self.prep, unsure, out, self.cfg, user_continues='User: go on (test)')
            self.assertEqual(rec['user_continues'], 'User: go on (test)')

    def test_freeze_refuses_a_met_background_stop_rule(self):
        prep = self.root / 'runs' / 'never-found-x' / 'prepare-stop'
        shutil.copytree(self.prep, prep)
        rec = json.loads((prep / 'prepare.json').read_text())
        rec['stop_backgrounds']['G2']['stop'] = True
        (prep / 'prepare.json').write_text(json.dumps(rec))
        with quiet(), patch.object(nf, 'uncommitted', return_value=''), self.assertRaisesRegex(SystemExit, 'Stop'):
            nf.freeze(prep, self.photo, self.root / 'runs' / 'never-found-x' / 'freeze-stop', self.cfg)

    # measure

    def test_full_run(self):
        frz, out = self.run_measure('full')
        rec = json.loads((frz / 'freeze.json').read_text())
        self.assertIn('subgrid/never_found.py', rec['code_sha256'])
        self.assertIn('runs/areas/dev_01/s2.tif', rec['inputs_sha256'])
        self.assertIn(nf.ARCHIVE, rec['inputs_sha256'])
        keys = []
        npz_get = np.lib.npyio.NpzFile.__getitem__

        def key_spy(z, key):
            keys.append(key)
            return npz_get(z, key)
        with quiet(), patch.object(np.lib.npyio.NpzFile, '__getitem__', key_spy):
            summary = nf.measure(frz, out, self.cfg)
        self.assertNotIn(OUTER, keys)                                   # no outer key is read
        self.assertTrue((frz / nf.MARKER).is_file())
        for f in ('raw.json', 'measures.csv', 'summary.json', 'result.json', 'figures/answers.png'):
            self.assertTrue((out / f).is_file(), f)
        res = json.loads((out / 'result.json').read_text())
        for f, h in res['outputs_sha256'].items():
            self.assertEqual(sha(out / f), h)
        raw = json.loads((out / 'raw.json').read_text())
        self.assertEqual(len(raw['spans']), 12)
        self.assertEqual(len(raw['copies']), 68)
        self.assertEqual(set(summary['answers']), {'G1', 'G2'})
        g1 = summary['groups']['G1']
        self.assertEqual(g1['spans'], 3)
        self.assertEqual(g1['q2']['areas']['dev_01']['copies'], 24)
        self.assertGreater(g1['q2']['auc'], 0.9)                          # a strong ridge on the axis in dev_01
        self.assertEqual([r['area'] for r in summary['question_4']][:1], ['dev_01'])
        q4 = {r['area']: r for r in summary['question_4']}
        self.assertEqual(q4['dev_01']['refitted_strong_all'], 1.0)
        self.assertEqual(q4['dev_02']['refitted_strong_all'], 0.0)
        self.assertEqual(set(summary['training_coverage']), {'fold_0', 'fold_1', 'final'})
        self.assertEqual(summary['training_coverage']['fold_0']['spans'], 4)     # dev_02 only
        self.assertEqual(summary['seeds']['G1']['q2']['agree_with_seed_0'], 5)
        self.assertIn('crossed_counts', summary)
        # Measure runs once, whatever the --out.
        with quiet(), self.assertRaisesRegex(SystemExit, 'Already measured'):
            nf.measure(frz, self.root / 'runs' / 'never-found-x' / 'measure-again', self.cfg)

    def test_measure_refuses_without_freeze_or_photo_record(self):
        empty = self.root / 'runs' / 'never-found-x' / 'no-freeze'
        empty.mkdir()
        with quiet(), self.assertRaisesRegex(SystemExit, 'No freeze record'):
            nf.measure(empty, self.root / 'runs' / 'never-found-x' / 'm0', self.cfg)
        frz, out = self.run_measure('photo')
        moved = self.photo.with_suffix('.bak')
        self.photo.rename(moved)
        try:
            with quiet(), self.assertRaisesRegex(SystemExit, 'Photo record'):
                nf.measure(frz, out, self.cfg)
        finally:
            moved.rename(self.photo)
        self.assertFalse((frz / nf.MARKER).exists() or out.exists())

    def test_measure_refuses_changed_inputs_before_the_marker(self):
        frz, out = self.run_measure('changed')
        rec = json.loads((frz / 'freeze.json').read_text())
        rec['inputs_sha256'][nf.ARCHIVE] = '0' * 64
        (frz / 'freeze.json').write_text(json.dumps(rec))
        with quiet(), self.assertRaisesRegex(SystemExit, 'Input differs'):
            nf.measure(frz, out, self.cfg)
        self.assertFalse((frz / nf.MARKER).exists())

    def test_raw_values_survive_a_later_crash(self):
        frz, out = self.run_measure('crash')
        with quiet(), patch.object(nf, 'summarise', side_effect=RuntimeError('crash after raw')):
            with self.assertRaisesRegex(RuntimeError, 'crash after raw'):
                nf.measure(frz, out, self.cfg)
        raw = json.loads((out / 'raw.json').read_text())
        self.assertEqual(len(raw['spans']), 12)
        self.assertFalse((out / 'summary.json').exists())
        self.assertTrue((frz / nf.MARKER).is_file())
        with quiet(), self.assertRaisesRegex(SystemExit, 'Already measured'):
            nf.measure(frz, self.root / 'runs' / 'never-found-x' / 'measure-crash-2', self.cfg)


# ---------- safety units ----------

class SafetyTests(unittest.TestCase):
    def test_two_runs_cannot_both_start(self):
        with TemporaryDirectory() as tmp:
            marker = Path(tmp) / nf.MARKER
            wins, errors = [], []
            barrier = threading.Barrier(8)

            def run():
                barrier.wait()
                try:
                    nf.claim(marker, 'x')
                    wins.append(1)
                except SystemExit:
                    errors.append(1)
            threads = [threading.Thread(target=run) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual((len(wins), len(errors)), (1, 7))

    def test_allowed_keys(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'a.npz'
            np.savez(p, dev_01=np.zeros(1), dev_16=np.ones(1))
            z = nf.AllowedKeys(np.load(p), ['dev_01'])
            self.assertEqual(float(z['dev_01'][0]), 0.0)
            with self.assertRaises(KeyError):
                z['dev_16']
            z.close()

    def test_code_hashes_include_this_module_when_run_as_main(self):
        with patch.dict(sys.modules):
            del sys.modules['subgrid.never_found']
            hashes = nf.code_hashes(nf.REPO)
        self.assertEqual(hashes['subgrid/never_found.py'], sha(nf.__file__))
        self.assertIn('subgrid/ridge_response.py', hashes)

    def test_clean_json(self):
        self.assertEqual(nf.clean({'a': np.float32(np.nan), 'b': [np.int64(2), np.inf], 'c': np.bool_(True)}),
                         {'a': None, 'b': [2, None], 'c': True})


if __name__ == '__main__':
    unittest.main()
