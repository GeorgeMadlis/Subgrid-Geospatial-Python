import unittest
from shapely.geometry import Polygon
from subgrid.osm_power import build_query, convert


class PowerConversion(unittest.TestCase):
    def test_clip_to_polygon_and_link_lines(self):
        aoi = Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])  # triangle: bbox is wider than the AOI
        data = {'elements': [
            {'type': 'node', 'id': 1, 'lat': 0.2, 'lon': 0.8, 'tags': {'power': 'tower', 'ref': '7'}},
            {'type': 'node', 'id': 2, 'lat': 0.8, 'lon': 0.2, 'tags': {'power': 'pole'}},  # in bbox, outside AOI
            {'type': 'node', 'id': 3, 'lat': 0.1, 'lon': 0.5, 'tags': {'power': 'pole'}},
            {'type': 'way', 'id': 10, 'nodes': [1, 2], 'tags': {'power': 'line', 'voltage': '110000'}},
        ]}
        features, counts, stats = convert(data, aoi)
        self.assertEqual([f['properties']['osm_id'] for f in features], [1, 3])
        self.assertEqual(counts, {'tower': 1, 'pole': 1})
        self.assertEqual(stats['nodes_outside_aoi_polygon'], 1)
        self.assertEqual(stats['unlinked_points'], 1)
        self.assertEqual(features[0]['properties']['lines'], [{'osm_way_id': 10, 'power': 'line', 'voltage': '110000'}])
        self.assertEqual(features[0]['geometry']['coordinates'], (0.8, 0.2))

    def test_query_uses_south_west_north_east(self):
        q = build_query(Polygon([(24.5, 58.4), (24.6, 58.4), (24.6, 58.5), (24.5, 58.5)]))
        self.assertIn('(58.4,24.5,58.5,24.6)', q)


if __name__ == '__main__': unittest.main()
