import unittest

import numpy as np
from shapely.geometry import LineString

from subgrid import corridor_review as review
from subgrid import tower_placement as placement
from subgrid import tower_profiles as profiles
from subgrid.tower_sequence import marginals


class RenewalTests(unittest.TestCase):
    def test_short_window_including_no_support(self):
        # Gaps 2 and 4, each with probability 1/2. For a two-cell window
        # the stationary prior gives equal mass to empty, first, second.
        np.testing.assert_allclose(marginals([2, 3], [0, 0, .5, 0, .5]), [2/6, 3/6])

    def test_variable_gaps_by_enumeration(self):
        weights = [3., 1., 2., .5, 2., 4.]
        mass = [0., 0., .25, .75]
        # Enumerate the first waiting time and all subsequent gaps, including
        # each possibility for the gap that carries us beyond the last cell.
        total = np.zeros(len(weights))
        def enumerate_paths(i, prob, positions):
            if i >= len(weights):
                total[positions] += prob
                return prob
            return sum(enumerate_paths(i+d, prob * weights[i] * mass[d], positions+[i])
                       for d in (2, 3))

        z = sum(enumerate_paths(i, p/2.75, []) for i, p in enumerate([1., 1., .75]))
        np.testing.assert_allclose(marginals(weights, mass), total/z)
        np.testing.assert_allclose(marginals(weights[::-1], mass), (total/z)[::-1])
        np.testing.assert_allclose(marginals([1.] * 70, mass), 1/2.75)

    def test_fixed_period_ties_are_exact(self):
        weights = [1.73, 1.05, .69, .31, .76, .9, 1.29, .41]
        scores = placement.fixed_marginals(weights, 3)
        np.testing.assert_allclose(scores, marginals(weights, [0., 0., 0., 1.]))
        self.assertEqual(scores[3:], scores[:-3])
        np.testing.assert_allclose(placement.fixed_marginals([2., 3.], 4), [2/7, 3/7])

    def test_reject_invalid_renewals(self):
        for weights, mass in (([1], [1]), ([1], [0, .9]), ([1], [0, -.2, 1.2]),
                              ([0], [0, 1]), ([np.nan], [0, 1])):
            with self.assertRaises(ValueError):
                marginals(weights, mass)


class PlacementTests(unittest.TestCase):
    def test_prior_and_radar_weights(self):
        mass = profiles.spacing([100., 275., 500.])
        self.assertEqual(mass[:20], [0.] * 20)
        self.assertEqual(len(mass), 101)
        self.assertAlmostEqual(sum(mass), 1.)
        w = profiles.weights(np.array([-3., -2., 0., 2., 3.]))
        self.assertEqual(w[0], w[1])
        self.assertEqual(w[3], w[4])
        self.assertAlmostEqual(np.mean(w), 1.)

    def test_identifiers_keep_way_node_and_tag_names_distinct(self):
        tags = {'ref': ' A ; ;B ', 'name': ' First Line '}
        self.assertEqual(profiles.identifiers({'id': 42, 'tags': tags}),
                         {('way', 42), ('ref', 'a'), ('ref', 'b'), ('name', 'first line')})

    def test_edges_and_75_metre_peak_suppression(self):
        s = np.zeros(31)
        s[[0, 10, 15, 30]] = [3., 2., 4., 1.]
        self.assertEqual(placement.peaks(s), [(0, 3.), (15, 4.), (30, 1.)])

    def test_distance_is_on_ground_and_one_to_one(self):
        r = {'xy': [[0, 1], [12, 16], [20, 1], [95, 0]], 'refs': [[0, 0], [100, 0]]}
        calls = [(0, .8), (1, .9), (2, .7), (3, .6)]
        self.assertEqual(list(placement.matched(calls, r)),
                         [(.9, 1, 0), (.8, 0, None), (.7, 2, None), (.6, 3, 1)])
        self.assertTrue(all(j is None for _, _, j in placement.matched(calls, r | {'refs': []})))

    def test_budget_includes_whole_ties_or_none(self):
        pairs = [(.8, 1, None), (.8, 2, None), (.9, 3, 0)]
        cut = placement.operating_point(pairs, 1.99)
        self.assertGreater(cut, .8)
        row = placement.report(pairs, 1.99, 1, cut, 1)
        self.assertEqual((row['hits'], row['false']), (1, 0))
        self.assertEqual(placement.operating_point(pairs, 2), 0.)

    def test_transfer_threshold_comes_only_from_development(self):
        routes = [dict(split=s, id=s, aoi=s, refs=[1] if s != 'road' else [], km=1.)
                  for s in ('dev', 'test_se', 'test_v5', 'road')]
        data = {s: [(.9, 1, None), (.8, 2, None), (.7, 3, 0)] for s in ('test_se', 'test_v5')}
        data.update(dev=[(.6, 4, None), (.5, 5, None)], road=[(.6, 6, None)])
        result = placement.evaluate(routes, data, 1)
        self.assertEqual(result['dev']['threshold'], result['transfer']['threshold'])
        self.assertEqual(result['transfer']['false_per_km'], 2.)
        self.assertEqual(result['matched_budget']['false_per_km'], 1.)
        self.assertEqual(result['road']['false'], 1.)
        self.assertIsNone(result['road']['recall'])


class ReviewTests(unittest.TestCase):
    def test_span_requires_both_ends_and_midpoint_on_one_path(self):
        coords = np.array([[0, 0], [200, 0], [400, 0], [600, 0], [800, 0]])
        line = LineString([(0, 0), (100, 100), (200, 0), (600, 0)])
        mask = review.hits(line, coords)
        self.assertEqual(mask.tolist(), [False, True, True, False])
        self.assertEqual(review.longest(mask), 2)
        self.assertEqual(review.longest([True, False, True]), 1)
        self.assertEqual(review.longest([]), 0)

    def test_budget_rounds_up_per_area_and_ignores_map_labels(self):
        rows = [dict(length=i, moss=11-i) for i in range(11)]
        review.review(rows)
        self.assertEqual([i for i, r in enumerate(rows) if r['length_review']], [9, 10])
        self.assertEqual([i for i, r in enumerate(rows) if r['moss_review']], [0, 1])

    def test_inferred_bridge_cannot_count_as_observed_fragment(self):
        c = np.array([[0, 0], [100, 0], [300, 0], [400, 0]])
        parts = [LineString(c[:2]), LineString(c[2:])]
        links = [(LineString(c), {'fragments': [0, 1]})]
        rows = [dict(length_review=True, moss_review=False)]
        counts = review.span_coverage(c, parts, links, rows)
        self.assertEqual(counts['any_fragment'], 2)
        self.assertEqual(counts['linked_max'], 3)
        self.assertEqual(counts['length_review_spans'], 3)
        self.assertEqual(counts['length_review_spans_without_bridges'], 2)
        self.assertEqual(counts['moss_review_spans'], 0)
        self.assertEqual(review.span_coverage(c, [], [], [])['any_path'], 0)


if __name__ == '__main__':
    unittest.main()
