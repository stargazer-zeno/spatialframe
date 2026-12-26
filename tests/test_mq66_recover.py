"""MQ66 synthetic checks. Run unittest discover -s tests -p 'test_mq66*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq66_predict import category, inspect, strength, predict, masks
from mq66_score import cost, pairs_summary, gate
from mq66_verify import quality


class Recover(unittest.TestCase):
    def setUp(self):
        self.points = np.zeros((133, 3))
        self.size = (150, 110)
        self.c = dict(h=np.array([-1, 0, 0, 0, 0]), g=np.array([1, 1, -1, 0, 0]),
                      side=np.array([0, 1, 0, -1, 0]), quality=np.array([0, -.1, .2, 0, 0]),
                      coin=np.ones(5), visible=np.array([2, 1, 0, 1, 2]),
                      part=np.array(["leg"]*5), tag=np.array(["other"]*5))
        self.bank = dict(direct=-np.ones((5, 2)), frame=np.ones((5, 2)),
                         question=-np.ones((5, 2)), BBh=np.ones(5))

    def test_joint_threshold(self):
        p = self.points
        p[13], p[15], p[14], p[16] = [20, 30, .5], [18, 80, .5], [60, 30, .7], [60, 90, .499]
        ready, _ = inspect(p, self.size, "leg", 0)
        np.testing.assert_array_equal(ready, [True, False])
        p[16, 2] = .5
        inspect(p, self.size, "leg", 1)
        with self.assertRaises(ValueError):
            inspect(p, self.size, "leg", -1)

    def test_toe_boundary(self):
        p = self.points
        p[17], p[18], p[19] = [150, 10, .99], [20, 30, .55], [1, 20, .6]
        ready, q = inspect(p, self.size, "foot", 0)
        self.assertTrue(ready[0])
        self.assertAlmostEqual(q[0], .55)
        p[18, 2] = .49
        self.assertFalse(inspect(p, self.size, "foot", 0)[0][0])

    def test_two_complete_too_close(self):
        p = self.points
        p[13:17] = [36, 55, .8]
        ready, _ = inspect(p, self.size, "leg", 0)
        self.assertTrue(ready.all())

    def test_strength(self):
        rng = np.random.default_rng(66)
        for _ in range(30):
            p = rng.uniform(-.1, 1.1, (133, 3))*[150, 110, 1]
            for part in ("leg", "foot"):
                np.testing.assert_allclose(strength(p, self.size, part), quality(p, self.size, part == "leg"))

    def test_priority_and_order(self):
        p = predict(self.c, self.bank)
        np.testing.assert_array_equal(p["P"], [-1, -1, 1, -1, -1])
        np.testing.assert_array_equal(p["V"], [-1, 1, 1, -1, -1])
        np.testing.assert_array_equal(p["I"], [-1, -1, 1, 1, -1])
        np.testing.assert_array_equal(p["B"], [1, -1, -1, -1, -1])
        self.assertTrue((p["F"] == -1).all())

    def test_tie(self):
        self.bank["question"][1] = [-1., 1.]
        self.assertEqual(predict(self.c, self.bank)["P"][1], 0)

    def test_unused_scores(self):
        old = predict(self.c, self.bank)["P"]
        self.bank["direct"][:4] *= -1
        self.bank["frame"][1:] *= -1
        self.bank["question"][[0, 3, 4]] *= -1
        np.testing.assert_array_equal(old, predict(self.c, self.bank)["P"])

    def test_cost(self):
        m = masks(self.c)
        self.assertEqual([cost(k, m) for k in "FQPSVG"], [10, 10, 8, 6, 6, 4])
        np.testing.assert_array_equal(m["rest"], [False]*4+[True])

    def test_text_priority(self):
        self.assertEqual(category("raising forward"), "lift")
        self.assertEqual(category("stepping FORWARD"), "forward")
        self.assertEqual(category("contact with the ice"), "other")

    def test_empty_links(self):
        links = {s: np.empty((0, 3), int) for s in ("change", "keep")}
        v = pairs_summary(links, {}, np.ones(3), np.ones(3, bool))
        self.assertTrue(all(x["n"] == 0 for x in v.values()))

    def test_gate(self):
        t = {k: 15 for k in "PQSVBILRZG"}
        t.update(F=15, G=14, left=4, right=10, coin=9)
        groups = {k: t for k in ("single", "recover", "foot", "leg", "all")}
        ci = {k: dict(vs_F=dict(ci=[.1, 4])) for k in ("single", "recover", "all")}
        d = dict(gaps=ci, counts=groups)
        self.assertTrue(all(gate(d).values()))
        t["G"] = 15
        t["B"] = 16
        ci["single"]["vs_F"]["ci"][0] = 0
        self.assertFalse(any(gate(d).values()))


if __name__ == "__main__":
    unittest.main()
