import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from subgrid import temporal_stage1 as t1


def rec(i, dt, tile, gen='2025-01-01', status='ok', platform='S2A'):
    return {'id': i, 'datetime': dt, 'tile': tile, 'generation_time': gen, 'platform': platform, 'status': status}


class Stage1Tests(unittest.TestCase):
    def test_partial_checkpoint_cannot_pass_as_a_complete_cohort(self):
        manifest = {'wp0_manifest_sha256': t1.WP0_MANIFEST_SHA256, 'areas': {'a': {}}}
        wp = {'partition_of_area': {'a': 'train', 'b': 'inner_val'}}
        with patch.object(t1, 'development_grids', return_value=(wp, {})), \
                patch.object(t1, 'load', return_value=manifest), self.assertRaisesRegex(SystemExit, 'Incomplete'):
            t1.checked_masks(Path('masks'))

    def test_mixed_or_failed_band_archive_stops_before_reading_windows(self):
        masks = {'areas': {'a': {}}}
        b = {'areas': {'a': {'failed': {'x': 'missing'}}}, 'rules': t1.RULES['bands'], 'masks_manifest_sha256': 'x'}
        with patch.object(t1, 'load', return_value=b), patch.object(t1, 'sha', return_value='y'):
            with self.assertRaisesRegex(SystemExit, 'different masks'):
                t1.checked_bands(Path('masks'), Path('bands'), masks)
            b['masks_manifest_sha256'] = 'y'
            with self.assertRaisesRegex(SystemExit, 'Incomplete or changed'):
                t1.checked_bands(Path('masks'), Path('bands'), masks)

    def test_source_index_beyond_255_survives_composition(self):
        items = [rec(str(i), '2025-06-01', 'T1') for i in range(284)]
        stack = np.full((len(items), 1, 2), 0, np.uint8)
        stack[-1, 0, 0] = 4
        _, _, source = t1.compose_days(stack, items)
        np.testing.assert_array_equal(source[0, 0], [283, t1.NONE])

    def test_unknown_baseline_cannot_silently_change_reflectance(self):
        items = [dict(rec('a', '2025-05-01', 'T1'), processing_baseline=None)]
        with self.assertRaisesRegex(ValueError, 'baseline'):
            t1.day_series(np.array([[[4]]]), items, np.ones((1, 4, 1, 1)), [0], t1.RULES['windows']['primary'])

    def test_deduplicate_keeps_latest_generation(self):
        rs = [rec('a1', '2025-06-01T09:40:00Z', 'T1', '2025-06-01'),
              rec('a2', '2025-06-01T09:40:00Z', 'T1', '2025-07-01'),
              rec('b', '2025-06-01T09:40:00Z', 'T2')]
        kept, dropped = t1.deduplicate(rs)
        self.assertEqual([r['id'] for r in kept], ['a2', 'b'])
        self.assertEqual([r['id'] for r in dropped], ['a1'])

    def test_same_day_prefers_valid_then_order(self):
        # Cell 0: first granule cloudy (9), second valid (4) -> 4 from granule 1.
        # Cell 1: both cloudy -> first granule's 8. Cell 2: no data in first, 10 in second -> 10.
        # Cell 3: no data anywhere -> 0 with no source.
        stack = np.array([[[9, 8, 0, 0]], [[4, 9, 10, 0]]], np.uint8)
        items = [rec('g0', '2025-06-01T09:30:00Z', 'T1'), rec('g1', '2025-06-01T09:40:00Z', 'T1')]
        names, comp, src = t1.compose_days(stack, items)
        self.assertEqual(names, ['2025-06-01'])
        np.testing.assert_array_equal(comp[0, 0], [4, 8, 10, 0])
        np.testing.assert_array_equal(src[0, 0], [1, 0, 1, t1.NONE])

    def test_failed_reads_are_not_observations(self):
        stack = np.array([[[4, 4]], [[5, 5]]], np.uint8)
        items = [rec('g0', '2025-06-01T09:30:00Z', 'T1', status='failed'),
                 rec('g1', '2025-06-02T09:30:00Z', 'T1')]
        names, comp, _ = t1.compose_days(stack, items)
        self.assertEqual(names, ['2025-06-02'])

    def test_partly_cloudy_rule(self):
        full_cloudy = np.array([[4, 9, 9, 4, 4, 4, 4, 4, 4, 4]], np.uint8)     # 20% cloud
        light = np.array([[4, 9, 4, 4, 4, 4, 4, 4, 4, 4]], np.uint8)           # 10%: not > 10%
        gap = np.array([[0, 9, 9, 4, 4, 4, 4, 4, 4, 4]], np.uint8)             # missing footprint
        overcast = np.array([[9] * 10], np.uint8)                               # no valid ground
        comp = np.stack([full_cloudy, light, gap, overcast, full_cloudy])
        names = ['2025-06-01', '2025-06-02', '2025-06-03', '2025-06-04', '2025-06-05']
        flags = t1.partly_cloudy(comp, names, ref_day='2025-06-05')
        self.assertEqual(flags.tolist(), [True, False, False, False, False])

    def test_window_and_earliest_best_day(self):
        stack = np.array([[[4, 9]], [[4, 9]], [[4, 4]]], np.uint8)
        items = [rec('g0', '2025-05-31T09:30:00Z', 'T1'), rec('g1', '2025-06-10T09:30:00Z', 'T1'),
                 rec('g2', '2025-06-20T09:30:00Z', 'T1')]
        stack[1] = [[4, 4]]
        r = t1.area_report(stack, items, 'none', {'june': ['2025-06-01', '2025-06-30']})
        w = r['windows']['june']
        self.assertEqual(w['days_with_any_data'], 2)
        self.assertEqual(w['best_day'], '2025-06-10')
        self.assertEqual(w['cells']['valid_4_7']['median'], 2.0)

    def test_band_href(self):
        h = ('https://x/IMG_DATA/R20m/T35VMF_20250502T093051_SCL_20m.tif')
        self.assertEqual(t1.band_href(h, 'B08'), 'https://x/IMG_DATA/R10m/T35VMF_20250502T093051_B08_10m.tif')
        with self.assertRaises(ValueError):
            t1.band_href('https://x/other.tif', 'B02')

    def test_day_series_offset_and_dn_validity(self):
        # One day, two cells valid by SCL; the second has DN 0 in one band, so it is invalid.
        stack = np.array([[[4, 5, 9]]], np.uint8)
        items = [dict(rec('g0', '2025-06-01T09:30:00Z', 'T1'), processing_baseline='05.11')]
        dn = np.zeros((1, 4, 1, 3), np.uint16)
        dn[0, :, 0, 0] = 1500
        dn[0, :, 0, 1] = [1500, 1500, 0, 1500]
        names, refl, valid = t1.day_series(stack, items, dn, np.array([0]), ['2025-05-01', '2025-08-31'])
        self.assertEqual(names, ['2025-06-01'])
        self.assertEqual(valid[0, 0].tolist(), [True, False, False])
        np.testing.assert_allclose(refl[0, :, 0, 0], 0.05)
        self.assertTrue(np.isnan(refl[0, :, 0, 1]).all())


if __name__ == '__main__':
    unittest.main()
