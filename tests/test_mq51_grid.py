"""Synthetic grid and separation tests. Run unittest discover -s tests -p 'test_mq51*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq51_grid import points
from mq51_pool import bilinear, measure, pool, summary


class Grid(unittest.TestCase):
    def test_read_rendered_slot(self):
        pair = [[1, 1], [3, 3]]
        req = [("act1_"+str(j), "which", pair, j) for j in (0, 1)]
        self.assertEqual(points(req, {"frame": 1}, "frame"), pair)
        self.assertEqual(points(req, {"frame": None}, "frame"), [])
        with self.assertRaises(ValueError):
            points(req[:1], {"frame": 1}, "frame")
        with self.assertRaises(ValueError):
            points([req[0], ("act1_1", "which", pair[::-1], 1)], {"frame": 1}, "frame")

    def test_centers_row_major(self):
        feat = np.arange(12).reshape(6, 2)
        out = pool(feat, [[1.5, .5], [.5, 1.5]], (2, 3))
        np.testing.assert_array_equal(out, feat[[1, 3]])

    def test_interpolate(self):
        out = bilinear([[1, 1], [.75, 1.5]], [2, 2])
        np.testing.assert_array_equal(out, [[.25]*4, [0, 0, .75, .25]])

    def test_border_replication(self):
        out = bilinear([[-.1, 0], [3, 1], [.5, 7]], [1, 3])
        np.testing.assert_array_equal(out, [[1, 0, 0], [0, 0, 1], [1, 0, 0]])

    def test_slot_exchange(self):
        uv = [[1.4, .1], [3.2, 1]]
        feat = np.arange(24).reshape(8, 3)
        np.testing.assert_allclose(pool(feat, uv, [2, 4])[::-1], pool(feat, uv[::-1], [2, 4]))

    def test_same_cell_separable(self):
        m = measure([[101, 50], [199, 50]], [300, 100], [1, 3])
        self.assertTrue(m["same"])
        self.assertAlmostEqual(m["tv"], .98/2)
        m = measure([[101, 101], [199, 199]], [300, 300], [3, 3])
        self.assertTrue(m["same"])
        self.assertGreater(m["tv"], .5)

    def test_different_cells_may_overlap(self):
        m = measure([[99, 80], [101, 80]], [200, 100], [1, 2])
        self.assertFalse(m["same"])
        self.assertAlmostEqual(m["tv"], .02)
        self.assertEqual(m["box"], 0.)

    def test_perturbation(self):
        m = measure([[5, 5], [15, 5]], [30, 10], [1, 3])
        self.assertEqual(m["tv"], 1.)
        self.assertEqual(m["worst"], .5)

    def test_denominator(self):
        m = measure([[5, 5], [15, 5]], [20, 10], [1, 2])
        s = summary([dict(m=None, tokens=3), dict(m=m, tokens=2)])
        self.assertEqual((s["n"], s["available"], s["missing"], s["tokens"]), (2, 1, 1, 5))
        self.assertEqual(s["worst"]["pass_count"], 1)

    def test_reject_bad_data(self):
        for uv in ([[0, 1], [2, 1]], [[-1, 1], [1, 0]], [[0, np.nan], [1, 1]]):
            with self.assertRaises(ValueError):
                measure(uv, [2, 2], [2, 2])
        with self.assertRaises(ValueError):
            pool(np.zeros((7, 8)), [[1, 1], [1, 2]], [2, 4])
