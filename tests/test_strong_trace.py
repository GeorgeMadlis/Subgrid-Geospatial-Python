import unittest

from subgrid.strong_trace import first_loss, piece_stats, populations, position_step


def flags(**kw):
    base = dict(raw_any=0, raw_one=0, extracted_any=0, extracted_one=0, candidate=0)
    base.update(kw)
    return {k: str(v) for k, v in base.items()}


def trace_row(**kw):
    row = {}
    for j in range(3):
        row.update({f'valid_{j}': '5', **{f'{s}_{j}': '1' for s in ('low', 'high', 'region', 'mask', 'branch',
                                                                     'pre', 'piece')}})
    row.update({k: str(v) for k, v in kw.items()})
    return row


class StrongTraceTests(unittest.TestCase):
    def test_first_loss_follows_the_stages(self):
        self.assertEqual(first_loss(flags()), 'no_raw_branch')
        self.assertEqual(first_loss(flags(raw_any=1)), 'lost_in_extraction')
        self.assertEqual(first_loss(flags(raw_any=1, extracted_any=1)), 'separate_extracted_pieces')
        self.assertEqual(first_loss(flags(raw_any=1, extracted_any=1, extracted_one=1)), 'other')
        self.assertEqual(first_loss(flags(candidate=1)), 'candidate')

    def test_position_step_ignores_high_in_disc(self):
        # A cell >= 0.6 inside the disc is not required: hysteresis may connect to one elsewhere.
        self.assertEqual(position_step(trace_row(high_0=0), 0), 'kept')
        self.assertEqual(position_step(trace_row(region_0=0, mask_0=0), 0), 'region')
        self.assertEqual(position_step(trace_row(piece_1=0), 1), 'piece')
        self.assertEqual(position_step(trace_row(valid_2=0, low_2=0), 2), 'valid')

    def test_populations_select_strong_spans_by_group(self):
        rows = [dict(key='a', group='G2', never_found='True', strong_A0_s0='True'),
                dict(key='b', group='G2', never_found='True', strong_A0_s0='False'),
                dict(key='c', group='G2', never_found='False', strong_A0_s0='True'),
                dict(key='d', group='G1', never_found='True', strong_A0_s0='True')]
        self.assertEqual(populations(rows), {'G2_strong_never_found': ['a'], 'G2_strong_found': ['c'],
                                             'G1_strong_never_found': ['d']})

    def test_piece_stats(self):
        self.assertEqual(piece_stats([]), {'count': 0})
        s = piece_stats([dict(length_m=100, n_samples=5, nfa_log10=2), dict(length_m=300, n_samples=15,
                                                                         nfa_log10=0.5)])
        self.assertEqual((s['count'], s['median_length_m'], s['min_nfa_log10'], s['max_length_m']),
                         (2, 200, 0.5, 300))


if __name__ == '__main__':
    unittest.main()
