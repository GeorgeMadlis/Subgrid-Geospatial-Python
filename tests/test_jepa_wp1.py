import unittest

import numpy as np

from subgrid import jepa_wp1_worker as w
from subgrid.jepa_wp1 import component_ap


class MaskTests(unittest.TestCase):
    def test_masks_inside_grid_with_halo_and_expected_sizes(self):
        rng = np.random.default_rng(0)
        sizes = {'strip': [], 'square': []}
        for _ in range(400):
            t, h, meta = w.make_mask(rng)
            self.assertFalse((t & h).any())
            self.assertTrue(t.any())
            grown = w.dilate(t.reshape(32, 32)).ravel()
            self.assertTrue(np.array_equal(grown & ~t, h))
            sizes[meta['kind']].append(int(t.sum()))
        self.assertTrue(all(n == 64 for n in sizes['square']))
        self.assertTrue(40 <= np.median(sizes['strip']) <= 56)
        self.assertGreater(len(sizes['strip']), 150)
        self.assertGreater(len(sizes['square']), 150)

    def test_stream_is_deterministic_and_context_excludes_hidden_tokens(self):
        valid = {'a': np.ones((186, 281), bool), 'b': np.ones((186, 281), bool)}
        origins = {k: w.crop_origins(v) for k, v in valid.items()}
        cfg = w.CFG
        s1 = w.crop_stream(np.random.default_rng(1), np.random.default_rng(2), ['a', 'b'], origins, 20, cfg)
        s2 = w.crop_stream(np.random.default_rng(1), np.random.default_rng(2), ['a', 'b'], origins, 20, cfg)
        self.assertEqual(w.stream_digest(s1), w.stream_digest(s2))
        (ci, ck), (ti, tk) = w.split_tokens(s1)
        for i, (_, r, c, t, h, _) in enumerate(s1):
            self.assertEqual(r % 2, 0)
            self.assertEqual(c % 2, 0)
            ctx = set(ci[i][ck[i]].tolist())
            self.assertFalse(ctx & set(np.flatnonzero(t | h).tolist()))
            self.assertEqual(set(ti[i][tk[i]].tolist()), set(np.flatnonzero(t).tolist()))
            self.assertEqual(len(ctx) + (t | h).sum(), 1024)

    def test_crop_origins_avoid_invalid_cells(self):
        v = np.ones((100, 101), bool)
        v[95, 95] = False
        o = w.crop_origins(v)
        self.assertTrue(len(o))
        for r, c in o:
            self.assertTrue(v[r:r + 64, c:c + 64].all())


class GridTests(unittest.TestCase):
    def test_tokenise_round_trip(self):
        x = np.random.default_rng(0).standard_normal((4, 186, 280)).astype(np.float32)
        z = w.tokenise(x)
        self.assertEqual(z.shape, (93 * 140, 16))
        self.assertTrue(np.array_equal(w.untokenise(z, 186, 280, 4), x))
        self.assertEqual(z[0, 0], x[0, 0, 0])
        self.assertEqual(z[1, 1], x[0, 0, 3])

    def test_tiles_assign_every_token_inside_its_tile(self):
        h, wd = 186, 280
        rows, cols, ri, cj = w.tiles(h, wd)
        self.assertEqual(rows[-1], h - 64)
        self.assertEqual(cols[-1], wd - 64)
        for R in range(h // 2):
            self.assertTrue(0 <= R - rows[ri[R]] // 2 < 32)
        for C in range(wd // 2):
            self.assertTrue(0 <= C - cols[cj[C]] // 2 < 32)

    def test_contrast_peaks_on_a_line_at_its_orientation(self):
        x = np.zeros((4, 40, 40), np.float32)
        x[:, 20, :] = 1.0                      # horizontal line: along columns
        f = w.contrast_features(x)
        self.assertEqual(f.shape, (20, 40, 40))
        horizontal = f[4:8]                    # 0 degrees
        vertical = f[12:16]                    # 90 degrees
        self.assertAlmostEqual(float(horizontal[0, 20, 20]), 1.0)
        self.assertLess(abs(float(vertical[0, 20, 20])), 1e-6)


class ScoreTests(unittest.TestCase):
    def test_component_ap_skips_single_class_and_trims_last_column(self):
        y1 = np.zeros((4, 5), np.int8)
        y1[0, 0] = 1
        y1[:, 4] = 1                           # trimmed column must not count
        y2 = np.zeros((4, 5), np.int8)
        p1 = np.zeros((4, 4), np.float32)
        p1[0, 0] = 0.9
        p2 = np.zeros((4, 4), np.float32)
        rows, mean = component_ap({'a': p1, 'b': p2}, {'a': y1, 'b': y2}, [(1, ['a']), (2, ['b'])])
        self.assertEqual(rows[0]['positive'], 1)
        self.assertAlmostEqual(rows[0]['ap'], 1.0)
        self.assertIsNone(rows[1]['ap'])
        self.assertAlmostEqual(mean, 1.0)


if __name__ == '__main__':
    unittest.main()
