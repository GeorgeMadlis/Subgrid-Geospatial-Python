import unittest

from subgrid.temporal_gate import advancing_arms


class GateTests(unittest.TestCase):
    def setUp(self):
        # Synthetic counts, independent of all archived maps.
        self.data = {p: {'A0': (4, 3), 'D2': (5, 2), 'D2-window': (4, 4), 'T1': (6, 5),
                         'T2': (6, 5), 'T1-cloudy': (20, 20)} for p in ('train', 'inner_val')}

    def test_strict_on_each_metric_including_the_date_control(self):
        self.assertEqual(advancing_arms(self.data), ('T1', 'T2'))
        self.data['train']['T1'] = (6, 4)
        self.assertEqual(advancing_arms(self.data), ('T2',))
        self.data['train']['T2'] = (5, 5)
        self.assertEqual(advancing_arms(self.data), ())

    def test_cannot_mix_winners_across_partitions_or_promote_cloudy(self):
        self.data['train']['T1'] = (0, 0)
        self.data['inner_val']['T2'] = (0, 0)
        self.assertEqual(advancing_arms(self.data), ())

    def test_missing_result_does_not_become_a_weak_control(self):
        del self.data['train']['D2']
        with self.assertRaises(ValueError):
            advancing_arms(self.data)

    def test_rejects_bad_counts_and_outer_substitution(self):
        for bad in [(63, 1), (2, 3), (6.2, 1), (1, -1), (1, True)]:
            self.data['inner_val']['T1'] = bad
            with self.assertRaises(ValueError):
                advancing_arms(self.data)
        self.data['outer'] = self.data.pop('inner_val')
        with self.assertRaises(ValueError):
            advancing_arms(self.data)
