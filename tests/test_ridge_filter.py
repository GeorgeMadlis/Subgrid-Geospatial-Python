import unittest

import numpy as np

from subgrid.ridge_filter import classify, summarise


class FilterTests(unittest.TestCase):
    def test_separate_pieces_are_not_one_route(self):
        hits = np.eye(3, dtype=bool)
        self.assertEqual(classify(1, 0, hits, np.array([True, False, False])), ('separate_pieces', [1, 2]))

    def test_one_rejected_piece_can_reach_all_positions(self):
        hits = np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0]], bool)
        self.assertEqual(classify(1, 0, hits, np.array([False, True, False])), ('one_piece', [0]))

    def test_already_missing_before_significance(self):
        self.assertEqual(classify(1, 0, np.zeros((0, 3), bool), np.zeros(0, bool)), ('before_cut', []))

    def test_candidate_or_missing_raw_or_all_retained_is_out_of_scope(self):
        for raw, candidate, passed in [(1, 1, False), (0, 0, False), (1, 0, True)]:
            self.assertEqual(classify(raw, candidate, np.ones((1, 3), bool), np.array([passed])), ('other', []))

    def test_omission_includes_areas_without_spans_in_piece_statistics(self):
        rows = [dict(component=1, reason='one_piece'), dict(component=2, reason='before_cut')]
        pieces = [dict(component=c, passed=False, lost_position=(c == 1), length_m=50, n_samples=2,
                       nfa_log10=1) for c in [1, 2, 3]]
        result = summarise(rows, pieces)
        self.assertEqual(result['all']['lost_position']['count'], 1)
        self.assertEqual(result['without_1']['rejected']['count'], 2)
        self.assertEqual(result['without_1']['one_piece'], 0)
