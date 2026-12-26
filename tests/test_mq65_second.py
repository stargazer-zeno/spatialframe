"""MQ65 synthetic checks. Run unittest discover -s tests -p 'test_mq65*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq65_data import different, first
from mq65_schedule import second, schedule, order, ACTIONS
from mq65_route import supply, policy
from mq65_score import gate
from mq65_verify import scalar


class Second(unittest.TestCase):
    def setUp(self):
        self.sha = np.array(["d3", "c0", "e2", "f1", "a6"])
        self.h = np.array([1, -1, 1, 0, -1])
        self.g = np.array([1, 1, 0, -1, 1])
        self.change = np.array([True, True, False, False, False])
        self.z = np.arange(10.).reshape(5, 2)
        self.c = dict(h=self.h, g=self.g, changed=self.change)
        self.bank = dict(frame=self.z, question=self.z-3.)
        self.a = first(self.sha, self.z, self.h, "hash")
        self.plan = schedule(self.a, self.h, self.g, self.change)

    def test_no_hidden_selection(self):
        np.testing.assert_array_equal(self.a["score"], [1., -2., 4., -8.])
        self.z[self.a["ix"], 1-self.a["j"]] = np.nan
        b = first(self.sha, self.z, self.h, "hash")
        for k, v in schedule(b, self.h, self.g, self.change).items():
            np.testing.assert_array_equal(v, self.plan[k])

    def test_screen_vs_body_palette(self):
        p = self.plan
        np.testing.assert_array_equal(p["T"], [2, 2, 1, 1])
        np.testing.assert_array_equal(p["X"], [2, 3, 1, 1])
        np.testing.assert_array_equal(p["C"], [3, 2, 1, 1])
        np.testing.assert_array_equal(p["R"], [0, 1, 1, 1])

    def test_opposite_color_on_anatomical_left(self):
        for h in (-1, 1):
            for g in (-1, 1):
                for j in (0, 1):
                    move, col = second(*map(np.array, ([j], [h], [g], [True])), "T")
                    self.assertTrue(move[0])
                    self.assertNotEqual(j ^ int(h < 0), int(col[0]) ^ int(g < 0))

    def test_no_jump_to_invalid_candidates(self):
        with self.assertRaises(ValueError):
            second(np.array([0]), np.array([1]), np.array([0]), np.array([True]), "C")
        with self.assertRaises(ValueError):
            supply(self.bank, self.c, np.array([4]), np.array([2]))

    def test_same_render(self):
        from PIL import Image
        im = Image.new("RGB", (128, 96))
        pts = [[30., 50.], [94., 50.]]
        s = [("act%d_%d" % (k, j), "q", pts, j) for k in (0, 1) for j in (0, 1)]
        slots = dict(frame=0, question=1)
        self.assertFalse(different(im, s, slots))
        s[2:] = [(n, q, [[44., 20.], [74., 40.]], j) for n, q, _, j in s[2:]]
        self.assertTrue(different(im, s, slots))

    def test_query_budget_and_fallback(self):
        seen = []
        def request(ix, code):
            seen.extend(ix)
            return supply(self.bank, self.c, ix, code)
        result = policy(self.plan, "T", 2, np.ones(5), request)
        self.assertEqual(seen, [0, 1])
        np.testing.assert_array_equal(result, [-1., -1., 1., 1., -1.])
        with self.assertRaises(ValueError):
            policy(self.plan, "T", 5, result, request)

    def test_scalar_equivalence(self):
        def request(ix, code):
            return supply(self.bank, self.c, ix, code)
        for method in ACTIONS:
            result = policy(self.plan, method, 4, np.zeros(5), request)
            for i, j in zip(self.a["ix"], self.a["j"]):
                z = np.stack([self.h[i]*self.z[i], self.g[i]*(self.z[i]-3)])
                score = scalar(method, z, j, self.h[i], self.g[i], self.change[i])
                self.assertEqual(result[i], np.sign(score))

    def test_no_call_at_zero(self):
        def reject(*args):
            self.fail("unexpected query")
        for method in ACTIONS:
            policy(self.plan, method, 0, np.zeros(5), reject)

    def test_rank(self):
        x, _ = order(np.array([-1., 1., 0.]), np.array(["b", "a", "z"]))
        np.testing.assert_array_equal(x, [2, 1, 0])
        with self.assertRaises(ValueError):
            order(np.array([1., np.nan]), np.array(["a", "b"]))

    def test_gate(self):
        rows = {k: [15, 1] for k in ("R63", "T63", "B", "V63", "W63", "X63")}
        rows["Z63"] = [10, 2]
        success = dict(ci=[1, 2])
        hits = dict(R63=2, T63=2)
        record = dict(rows=rows, effects=dict(R63=dict(F=success), T63=dict(R63=success, C63=success)),
                      counts=dict(leg=hits, foot=hits))
        d = dict(hash=record, red=record, blue=record)
        self.assertTrue(all(all(v.values()) for v in gate(d).values()))
        rows["Z63"] = [10, 1]
        hits["T63"] = 1
        self.assertFalse(gate(d)["cost"]["random"])
        self.assertFalse(gate(d)["location"]["parts"])


if __name__ == "__main__":
    unittest.main()
