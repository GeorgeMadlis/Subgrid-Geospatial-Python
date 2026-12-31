import unittest

import numpy as np

from subgrid import ranking_new_score as rs


def flag_rows(set_, area, seed, arm, hits, n=10, sixty=None):
    """n spans, the first `hits` shortlisted at 40 m (and `sixty` at 60 m, default the same)."""
    sixty = hits if sixty is None else sixty
    return [{'set': set_, 'family': rs.SETS[set_][0], 'map': f'x_s{seed}', 'seed': seed, 'area': area,
             'pair': f'{j}-{j + 1}', 'way': 1, 'stratum': 'long', 'arm': arm, 'all': 1, 'primary': int(j < hits),
             'primary_60m': int(j < sixty), 'primary_unbridged': int(j < hits)} for j in range(n)]


def total(set_, area, seed, arm, off):
    return {'set': set_, 'family': rs.SETS[set_][0], 'map': f'x_s{seed}', 'seed': seed, 'area': area, 'arm': arm,
            'used_km': 1.0, 'allowed_km': 2.0, 'off_power_km': off, 'bridges': 0, 'bridge_km': 0.0,
            'shortlisted_paths': 1, 'paths': 3, 'over_budget_paths': 0, 'empty': False, 'median_length_m': 1.0}


class VerdictTests(unittest.TestCase):
    def v(self, g, lo, hi, n1=0.0, off=1.0):
        return rs.verdict(g, lo, hi, n1, off)

    def test_table_order(self):
        self.assertEqual(self.v(0.20, 0.06, 0.30)['verdict'], 'Established worthwhile improvement')
        self.assertEqual(self.v(0.08, 0.01, 0.20)['verdict'], 'Success')
        self.assertEqual(self.v(0.03, 0.01, 0.06)['verdict'], 'Improvement below the margin')
        self.assertEqual(self.v(0.03, 0.01, 0.04)['verdict'], 'Improvement below the margin')
        self.assertEqual(self.v(0.10, -0.02, 0.25)['verdict'], 'Inconclusive')
        self.assertEqual(self.v(0.00, -0.04, 0.04)['verdict'], 'Fell short')

    def test_margin_is_inclusive(self):
        self.assertEqual(self.v(0.10, rs.DELTA, 0.2)['verdict'], 'Established worthwhile improvement')
        self.assertEqual(self.v(rs.DELTA, 0.001, 0.2)['verdict'], 'Success')
        self.assertEqual(self.v(0.01, 0.0, rs.DELTA)['verdict'], 'Inconclusive')

    def test_worse_only_below_zero(self):
        self.assertTrue(self.v(-0.10, -0.2, -0.01)['E_worse_than_F'])
        self.assertFalse(self.v(-0.01, -0.05, 0.01)['E_worse_than_F'])

    def test_guardrail_keeps_the_verdict_but_establishes_nothing(self):
        for n1, off in ((-0.031, 1.0), (0.0, 1.11)):
            r = self.v(0.20, 0.06, 0.30, n1, off)
            self.assertEqual(r['verdict'], 'Established worthwhile improvement')
            self.assertFalse(r['guardrails_met'])
            self.assertFalse(r['improvement_established'])
            self.assertFalse(r['E_becomes_default'])
        r = self.v(0.20, 0.06, 0.30, -0.03, 1.10)
        self.assertTrue(r['guardrails_met'] and r['improvement_established'])

    def test_below_margin_never_establishes(self):
        self.assertFalse(self.v(0.03, 0.01, 0.06)['improvement_established'])


class BootstrapTests(unittest.TestCase):
    def test_equal_arms_give_zero(self):
        b = rs.bootstrap([5, 3, 4], [5, 3, 4], reps=500)
        self.assertEqual((b['lower'], b['upper'], b['zero_F_replicates']), (0.0, 0.0, 0))

    def test_seeded_and_paired(self):
        e, f = [12, 3, 8, 10], [10, 4, 5, 10]
        a, b = rs.bootstrap(e, f, reps=2000), rs.bootstrap(e, f, reps=2000)
        self.assertEqual(a, b)
        self.assertLess(a['lower'], rs.relative_gain(sum(e), sum(f)))
        self.assertGreater(a['upper'], rs.relative_gain(sum(e), sum(f)))
        # Resampling areas, not arms: a replicate of area 1 alone gives -0.25, of area 3 alone +0.6.
        self.assertGreaterEqual(a['lower'], -0.25)
        self.assertLessEqual(a['upper'], 0.6)

    def test_zero_F_replicates_are_counted_and_left_out(self):
        b = rs.bootstrap([2, 4], [0, 4], reps=4000)
        self.assertGreater(b['zero_F_replicates'], 0)
        self.assertTrue(np.isfinite(b['lower']) and np.isfinite(b['upper']))
        self.assertAlmostEqual(b['lower'], 0.0)

    def test_leave_one_out(self):
        loo = rs.leave_one_out([12, 3], [10, 4], ['a', 'b'])
        self.assertEqual(loo, {'a': -0.25, 'b': 0.2})
        self.assertIsNone(rs.relative_gain(3, 0))


class SummaryTests(unittest.TestCase):
    def build(self):
        areas = ('a1', 'a2')
        flags, totals = [], []
        hits = {('N1', 'F'): 5, ('N1', 'E'): 5, ('N2', 'F'): 4, ('N2', 'E'): 6, ('N3', 'F'): 4, ('N3', 'E'): 5}
        for s in ('N1', 'N2', 'N3'):
            for a in areas:
                for seed in rs.SEEDS:
                    for arm in rs.ARMS:
                        h = hits.get((s, arm), 2)
                        flags += flag_rows(s, a, seed, arm, h, sixty=9 if arm == 'F' else None)
                        totals.append(total(s, a, seed, arm, {'F': 1.0, 'E': 1.05}.get(arm, 3.0)))
        return flags, totals, areas

    def test_primary_statistic_uses_N2_and_N3_at_40_m(self):
        flags, totals, areas = self.build()
        out = rs.summarise(flags, totals, [], areas)
        # N2 + N3: E (6 + 5) x 2 areas x 5 seeds = 110, F (4 + 4) x 10 = 80.
        self.assertAlmostEqual(out['verdict']['G'], 30 / 80)
        self.assertEqual(out['primary_by_area'], {'E': {'a1': 55, 'a2': 55}, 'F': {'a1': 40, 'a2': 40}})
        self.assertEqual(out['verdict']['N1_G'], 0.0)
        self.assertAlmostEqual(out['verdict']['off_power_ratio'], 1.05)
        self.assertEqual(out['verdict']['verdict'], 'Established worthwhile improvement')
        self.assertTrue(out['verdict']['improvement_established'])
        self.assertEqual(out['by_set']['N2']['counts']['F']['primary_60m'], 90)
        self.assertAlmostEqual(out['by_set']['N2']['G'], 0.5)
        self.assertAlmostEqual(out['by_set']['N3']['G'], 0.25)
        self.assertEqual(out['combined_pipelines_descriptive']['N2+E vs N1+F'], {'E': 60, 'F': 50, 'relative': 0.2})
        self.assertEqual(out['totals_by_set']['N1']['E']['shortlisted_paths'], 10)

    def test_N1_loss_fails_the_guardrail_only(self):
        flags, totals, areas = self.build()
        flags = [f for f in flags if not (f['set'] == 'N1' and f['arm'] == 'E')]
        for a in areas:
            for seed in rs.SEEDS:
                flags += flag_rows('N1', a, seed, 'E', 4)
        out = rs.summarise(flags, totals, [], areas)
        self.assertAlmostEqual(out['verdict']['N1_G'], -0.2)
        self.assertEqual(out['verdict']['verdict'], 'Established worthwhile improvement')
        self.assertFalse(out['verdict']['improvement_established'])


def path(set_, arm_e, arm_f, wkt, length=100.0, off=80.0, area='a1', i=0):
    return {'set': set_, 'map': 'A0_s0', 'area': area, 'path': i, 'length_m': length, 'off_power_m': off,
            'in_E': arm_e, 'in_F': arm_f, 'wkt': wkt}


class AuditTests(unittest.TestCase):
    def test_pools(self):
        rows = [path('N1', True, False, 'L1'), path('N1', False, True, 'L2'), path('N1', True, True, 'L3'),
                path('N1', True, False, 'L4', off=49.0), path('N2', True, False, 'L1', i=5),
                path('N3', True, False, 'L5'), path('N3', False, True, 'L5'),
                {'set': 'N1', 'map': 'A0_s0', 'area': 'a1', 'path': 9, 'length_m': 1.0, 'in_E': False,
                 'in_F': False}]
        pools = rs.audit_pools(rows)
        self.assertEqual([r['wkt'] for r in pools['E_only']], ['L1'])
        self.assertEqual(pools['E_only'][0]['set'], 'N1')
        self.assertEqual([r['wkt'] for r in pools['F_only']], ['L2'])

    def test_sample_is_capped_blinded_and_seeded(self):
        rows = [path('N2', True, False, f'E{i}', i=i) for i in range(40)]
        rows += [path('N3', False, True, f'F{i}', i=i) for i in range(12)]
        sample, key, pools = rs.audit_sample(rows)
        self.assertEqual(pools, {'E_only': 40, 'F_only': 12})
        self.assertEqual(len(sample), 42)
        self.assertEqual(Counter_of(key), {'E_only': 30, 'F_only': 12})
        self.assertEqual(sorted(sample[0]), ['area', 'audit_id', 'wkt'])
        self.assertEqual([s['audit_id'] for s in sample], [f'A{j:02d}' for j in range(1, 43)])
        self.assertEqual(rs.audit_sample(rows), (sample, key, pools))
        pool_order = [key[s['audit_id']]['pool'] for s in sample]
        self.assertNotEqual(pool_order, sorted(pool_order))


def Counter_of(key):
    out = {}
    for v in key.values():
        out[v['pool']] = out.get(v['pool'], 0) + 1
    return out


class MapTests(unittest.TestCase):
    def test_map_sets(self):
        maps = rs.new_maps()
        self.assertEqual(len(maps), 15)
        for set_, fam, label, seed, name, kind in maps:
            self.assertEqual((fam, name, kind), {'N1': ('A0', 'N1_A0', 'B'), 'N2': ('C', 'N1_A0', 'C'),
                                                 'N3': ('U', 'N3_U', 'B')}[set_])
            self.assertEqual(label, f"{'U' if set_ == 'N3' else 'A0'}_s{seed}")


if __name__ == '__main__':
    unittest.main()
