import unittest

from subgrid import jepa_wp0 as wp0


class IdentifierTests(unittest.TestCase):
    def test_multi_value_references_split_and_normalise(self):
        self.assertEqual(wp0.ref_tokens({'ref': '503;037;108B'}), {'503', '037', '108B'})
        self.assertEqual(wp0.ref_tokens({'ref': 'L037'}), {'037'})
        self.assertEqual(wp0.ref_tokens({'ref': 'Elering'}), set())

    def test_endpoint_names_ignore_voltage_and_order(self):
        a = wp0.name_pairs({'name': 'Sindi — Harku 330Kv'})
        b = wp0.name_pairs({'name': 'Sindi — Harku & Kullamaa — Lihula & Lihula — Martna 330, 110 kV'})
        self.assertEqual(a, {('harku', 'sindi')})
        self.assertIn(('harku', 'sindi'), b)
        self.assertIn(('kullamaa', 'lihula'), b)
        self.assertEqual(wp0.name_pairs({'name': 'Harku - Sindi'}), {('harku', 'sindi')})
        self.assertEqual(wp0.name_pairs({'name': 'Elering'}), set())


class GraphTests(unittest.TestCase):
    def area(self, aid, x0, split='dev', fold=0):
        return {'aoi_id': aid, 'split': split, 'bounds': [x0, 0, x0 + 2000, 2000], 'fold': fold}

    def test_reference_link_without_shared_way_is_joined_and_flagged(self):
        items = [self.area('a', 0), self.area('b', 50000), self.area('c', 100000)]
        empty = ({}, {}, set(), {}, {})
        index = {'a': ({}, {1: {}}, set(), {'503': {1}}, {}), 'b': ({}, {2: {}}, set(), {'503': {2}}, {}),
                 'c': empty}
        links = wp0.link_areas(items, index)
        self.assertEqual(len(links), 1)
        self.assertTrue(links[0]['review'])
        self.assertEqual(wp0.components(items, links), [['a', 'b'], ['c']])

    def test_footprint_halo_links_nearby_areas(self):
        items = [self.area('a', 0), self.area('b', 3500)]
        empty = ({}, {}, set(), {}, {})
        links = wp0.link_areas(items, {'a': empty, 'b': empty})
        self.assertEqual(len(links), 1)
        self.assertFalse(links[0]['review'])

    def test_assignment_keeps_components_whole_and_is_deterministic(self):
        comps = [{'areas': [str(i)]} for i in range(10)]
        hv = [40, 30, 20, 10, 5, 5, 0, 0, 0, 0]
        n = [1] * 10
        first, second = wp0.assign(comps, hv, n), wp0.assign(comps, hv, n)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(range(10)))
        self.assertEqual(set(first.values()), {'train', 'inner_val', 'outer'})


if __name__ == '__main__':
    unittest.main()
