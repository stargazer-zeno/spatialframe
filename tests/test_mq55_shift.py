"""Synthetic tests of MQ55 translations, score signs, and the two decision rules.

python -B -m unittest discover -s tests -p 'test_mq55*.py' -v
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq55_geometry import choose, translate, preserved
from mq55_capture import placement, check, RESERVE
from mq55_score import effects, gate, predict, summarize
from mq55_verify import scalar
from mq55_chart import chart


class Translate(unittest.TestCase):
    def test_exact_pixels(self):
        xy = [[50.3, 53.2], [120.5, 70.]]
        size = [200, 160]
        reason, dy = choose(1, xy, size)
        self.assertEqual(reason, "shift")
        self.assertEqual(abs(dy), 40)
        self.assertTrue(preserved(xy, size, dy))
        moved = translate(xy, dy)
        np.testing.assert_allclose(np.subtract(moved, xy), [[0, dy], [0, dy]])
        self.assertEqual(choose(1, xy, size), (reason, dy))

    def test_clip_and_missing(self):
        self.assertEqual(choose(3, [], (80, 70)), ("absent", 0))
        self.assertEqual(choose(3, [[0, 50], [64, 50]], (80, 70)), ("edge", 0))
        self.assertEqual(choose(3, [[15, 7], [50, 62]], (80, 70)), ("no_space", 0))

    def test_no_partial_overlap(self):
        xy = [[20, 30], [50, 45]]
        self.assertFalse(preserved(xy, (80, 70), 1))
        self.assertTrue(preserved(xy, (80, 70), 16))

    def test_only_position(self):
        xy = [[20, 30], [50, 45]]
        g = [None, None, ("a", "ask", xy, 0), ("b", "ask", xy, 1)]
        result = placement(g, -13)
        self.assertEqual([r[3] for r in result], [0, 1, 0, 1])
        self.assertEqual({r[1] for r in result}, {"ask"})
        self.assertEqual(result[2][2], [[20, 17], [50, 32]])
        self.assertEqual(xy, [[20, 30], [50, 45]])
        with self.assertRaises(ValueError):
            placement(g, 0)
        with self.assertRaises(ValueError):
            placement([None, None, g[3], g[2]], 5)

    def test_tokens(self):
        row = dict(i=1, stamp="a", free=RESERVE, scores=np.ones((2, 4, 10)), tokens=np.ones((2, 4)))
        jobs = [(1, None, None, "a")]
        check([row], jobs)
        row["tokens"][0, 1] = 2
        with self.assertRaises(ValueError):
            check([row], jobs)


class Decision(unittest.TestCase):
    def test_reference_replay(self):
        rng = np.random.default_rng(55)
        values = rng.normal(size=(12, 2, 4, 10))*500
        h = np.tile([1, -1], 6)
        w = rng.normal(size=(12, 4))
        predicted = predict(values, h, w)
        actual = np.column_stack([predicted[k] for k in ("B", "raw", "delta")])
        expected = [scalar(v, a, b) for v, a, b in zip(values, h, w)]
        np.testing.assert_equal(actual, expected)

    def test_q_only_and_oriented(self):
        values = np.zeros((2, 2, 4, 10))
        values[:, 0, 0, 8:10] = 3
        values[:, 0, 3, 6:8] = 5
        h = np.array([1, -1])
        w = np.ones((2, 4))
        a = predict(values, h, w)
        np.testing.assert_equal(a["delta"], [-1, 1])
        np.testing.assert_equal(a["raw"][0], [1, 0, 1, 0])
        values[:, 1, :, 8] += np.arange(4)*3
        b = predict(values, h, w)
        np.testing.assert_equal(a["delta"], b["delta"])
        np.testing.assert_equal(a["B"][:, ::2], b["B"][:, ::2])

    def test_common_bias_cancels(self):
        x = np.zeros((1, 2, 4, 10))
        x[:, :, [0, 2], 6:8] = 10
        y = predict(x, np.array([1]), np.ones((1, 4)))
        np.testing.assert_equal(y["delta"], [0])
        self.assertTrue(np.all(y["raw"] == -1))

    def test_interaction(self):
        hit = np.array([[1., 0., 0., 1.], [0., 1., 1., 0.], [1., 1., 0., 0.]])
        gaps = effects(hit)
        np.testing.assert_equal(gaps["interaction"], [2, -2, 0])
        np.testing.assert_equal(gaps["interaction"], gaps["placement"]-gaps["placement_W"])

    def test_missing_rows_dilute_not_reverse(self):
        pred = dict(B=np.array([[1, -1, -1, 1], [1, 1, 1, 1]]),
                    raw=np.array([[1, -1, -1, 1], [1, 1, 1, 1]]), delta=np.ones(2))
        report = summarize(pred, np.ones(2), np.arange(2), np.arange(2), np.ones(2, bool))
        self.assertEqual(report["effects"]["B_interaction"]["pp"], 100.)
        self.assertEqual(report["moved_flips"]["B"], [1, 1])

    def test_gates_independent(self):
        g = {k: {"ci": [1., 2.], "pp": 1.5} for k in
             ("B_placement", "B_interaction", "raw_interaction", "delta_vs_raw", "delta_vs_B")}
        subsets = {"shift": {"effects": g}, "exact": {"effects": g}}
        g["delta_vs_B"]["ci"][0] = 0.
        self.assertEqual(gate(subsets), dict(mechanism=True, method=False))
        g["raw_interaction"]["pp"] = -1.
        self.assertFalse(gate(subsets)["mechanism"])

    def test_range(self):
        g = {k: {"ci": [-29., 19.], "pp": -1.} for k in
             ("B_placement", "B_placement_W", "B_interaction", "delta_vs_raw", "delta_vs_B")}
        svg = chart({k: {"subsets": {"shift": {"effects": g}}} for k in ("q4", "q8")})
        self.assertEqual(svg.count("<circle"), 10)
        self.assertIn("-29.00", svg)


if __name__ == "__main__":
    unittest.main()
