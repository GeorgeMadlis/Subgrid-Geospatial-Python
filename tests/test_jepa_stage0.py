import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import LineString

from subgrid import jepa_stage0 as diag


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.p = np.full((20, 40), 0.75)
        self.span = {'a': [0, 0], 'b': [400, 0]}
        self.t = [10, 0, 0, 0, -10, 100]

    def profile(self, *branches):
        return diag.profile(self.span, branches, self.p, self.t, 40, 60)

    def test_gap_includes_ends_and_whole_span(self):
        self.assertEqual(diag.longest_gap([0, 0, 1, 0], 0.5), 1)
        self.assertEqual(diag.longest_gap([1, 1, 1], 0.5), 0)
        self.assertEqual(diag.longest_gap([1, 0, 0], 3), 6)
        row = self.profile()
        self.assertEqual(row['max_gap_m'], 400)
        self.assertEqual(row['pieces'], 0)
        self.assertIsNone(row['offset_abs_p50_m'])

    def test_broken_collinear_ridge(self):
        row = self.profile(LineString([(0, 0), (100, 0)]), LineString([(300, 0), (400, 0)]))
        self.assertEqual(row['near_fraction'], 0.7)
        self.assertEqual(row['max_gap_m'], 120)
        self.assertEqual(row['pieces_per_km'], 5)
        self.assertEqual(row['aligned_near'], 0.5)
        self.assertEqual(row['aligned_missing'], 0.5)
        self.assertEqual(row['axis_p50'], 0.75)

    def test_offsets_include_boundaries_and_accept_reversed_direction(self):
        for offset in (40, -40, 45, -60):
            row = self.profile(LineString([(400, offset), (0, offset)]))
            self.assertEqual(row['near_fraction'], int(abs(offset) <= 40))
            self.assertEqual(row['aligned_wide_only'], int(abs(offset) > 40))
            self.assertEqual(row['offset_signed_p50_m'], offset)
            self.assertEqual(row['offset_abs_p50_m'], abs(offset))

    def test_closest_parallel_line_and_crossing(self):
        cross = LineString([(100, -90), (100, 90)])
        row = self.profile(cross)
        self.assertEqual(row['near_fraction'], 0.2)
        self.assertEqual(row['aligned_missing'], 1)
        row = self.profile(cross, LineString([(0, 45), (400, 45)]), LineString([(0, -5), (400, -5)]))
        self.assertEqual(row['offset_signed_p50_m'], -5)
        self.assertEqual(row['aligned_near'], 1)

    def test_rotated_axis_and_missing_pixels(self):
        self.span = {'a': [20, 50], 'b': [20, -50]}
        self.p[:10, :] = np.nan
        row = self.profile(LineString([(30, 50), (30, -50)]))
        self.assertEqual(row['finite_fraction'], .5)
        self.assertEqual(row['axis_p50'], .75)
        self.assertEqual(row['offset_signed_p50_m'], 10)
        self.p[:] = np.nan
        self.assertIsNone(self.profile()['axis_p50'])

    def test_zero_length_span(self):
        self.span['b'] = self.span['a']
        with self.assertRaisesRegex(ValueError, 'Coincident'):
            self.profile()

    def test_multiple_pieces_do_not_make_one_line(self):
        pieces = [LineString([(0, 0), (190, 0)]), LineString([(210, 0), (400, 0)])]
        any_piece, one = diag.support_flags(pieces, diag.jc.span_points([self.span]), 40)
        self.assertTrue(any_piece[0])
        self.assertFalse(one[0])

    def test_linked_path_lost_to_budget(self):
        # The primary rule stops at the first over-budget path.
        pieces = [{'geom': LineString([(0, 0), (120, 0)])},
                  {'geom': LineString([(280, 0), (399, 0)])}]
        item = {'valid': np.ones_like(self.p, bool), 'transform': self.t,
                'maps': {'MOSS_max': np.zeros_like(self.p)}}
        with patch.object(diag.linear_v5, 'extract_nms', return_value=pieces) as extract:
            rows, cost = diag.trace(item, self.p, [self.span], None, diag.jc.SEARCH)
        self.assertEqual(extract.call_args_list[0].kwargs, {'use_nfa': False})
        self.assertEqual(extract.call_args_list[1].kwargs, {'eps_log10': 0.0})
        self.assertEqual(rows[0]['extracted_any'], 0)
        self.assertEqual(rows[0]['gained_at_link'], 1)
        self.assertEqual(rows[0]['candidate'], 1)
        self.assertEqual(rows[0]['lost_at_shortlist'], 1)
        self.assertEqual(cost['shortlist_size'], 0)
        self.assertAlmostEqual(cost['candidate_km'], 0.399)

    def test_empty_area_includes_costs(self):
        item = {'valid': np.ones_like(self.p, bool), 'transform': self.t,
                'maps': {'MOSS_max': self.p}}
        rows, area = diag.trace(item, np.zeros_like(self.p), [], None, diag.jc.SEARCH)
        self.assertEqual(rows, [])
        self.assertEqual(area['paths'], 0)
        self.assertGreater(area['primary_stop_allowed_km'], 0)


class ArchiveTest(unittest.TestCase):
    def test_no_release_no_map_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'fits').mkdir()
            (root / 'fits' / 'inner_val_scored').touch()
            with self.assertRaisesRegex(ValueError, 'OUTER_UNSEALED'):
                diag.verify_release(root, lambda *_: self.fail('unexpected read'))

    def test_wrong_flag_or_length_rejected(self):
        rows = [dict(candidate=1, shortlisted=0, unbridged=0, shortlisted_wide=0)]
        cost = dict(paths=1, candidate_km=2, primary_stop_km=0, primary_stop_allowed_km=1, off_power_km=0)
        saved = dict(cost, all=[True], primary_stop=[False], primary_stop_unbridged=[False],
                     primary_stop_60m=[False])
        diag.check_reconstruction(rows, cost, saved)
        with self.assertRaisesRegex(ValueError, 'flag mismatch'):
            diag.check_reconstruction(rows, cost, {**saved, 'all': [False]})
        with self.assertRaisesRegex(ValueError, 'budget mismatch'):
            diag.check_reconstruction(rows, cost, {**saved, 'candidate_km': 1.99})

    def test_unmatched_spans_rejected(self):
        with self.assertRaisesRegex(ValueError, 'order changed'):
            diag.summarise([{'pair': 'a'}], [], [{'pair': 'b'}])
