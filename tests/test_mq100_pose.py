"""MQ100 synthetic checks for first-pass information, training and cost accounting.

python -B -m unittest discover -s tests -p 'test_mq100*.py' -v
No model weights, original observations or answers are used.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq100_policy as m
from mq100_pose import pair_vote
from mq100_check import columns, gradients, substitution


class Agent(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.z = rng.normal(size=(10, 2, 10))
        self.y = np.array([1, -1]*5)
        self.starts = np.arange(10) % 2
        self.src = {"q4":(self.z, self.y), "q8":(-self.z, -self.y)}
        self.model = m.fit(self.src, self.y)

    def test_first_only(self):
        r = m.schedule(self.z, self.starts, self.model)
        changed = self.z.copy()
        changed[np.arange(10), 1-self.starts] = np.nan
        other = m.schedule(changed, self.starts, self.model)
        for k in (*m.RULES, "stop"):
            np.testing.assert_array_equal(other[k], r[k])

    def test_nonfinite_visible(self):
        self.z[2, 0, 4] = np.nan
        with self.assertRaises(ValueError):
            m.schedule(self.z, self.starts, self.model)

    def test_orientation(self):
        z = self.z[np.arange(10), self.starts]
        a = m.features(z, 1-2*self.starts)
        b, s = columns(self.z, self.starts)
        np.testing.assert_allclose(a, b)
        np.testing.assert_array_equal(m.vote(a[:, 7]), s)
        np.testing.assert_allclose(m.features(z+20, 1-2*self.starts), a, atol=1e-12)

    def test_soft_preferences(self):
        p = m.targets(np.array([-1, 1, 1, -1]), np.array([1, -1, 1, -1]), np.ones(4))
        np.testing.assert_array_equal(p["benefit"], [1, 0, .5, .5])
        np.testing.assert_array_equal(p["error"], [1, 0, 0, 1])

    def test_calculus(self):
        data = {k:(z, y, None) for k, (z, y) in self.src.items()}
        self.assertLess(max(gradients(data, self.y, self.model).values()), 1e-8)

    def test_repeatable_quota(self):
        x = np.ones(240)
        a = m.top_half(x)
        self.assertEqual(a.sum(), 120)
        np.testing.assert_array_equal(a, m.top_half(x))
        with self.assertRaises(ValueError):
            m.top_half(x[:-1])

    def test_budget(self):
        cost = m.usage(np.array([0, 1, 2, 2, 1, 0]), np.array([True]*3+[False]*3))
        self.assertEqual(cost, dict(pose=3, pair=1, single=1, fallback=1, inputs=9, reserved=12))

    def test_forced_harm(self):
        routes = m.schedule(self.z, self.starts, self.model)
        routes["stop"] = self.y
        z = m.evaluate(routes, np.full(10, 2), -self.y, pair_vote(self.z), self.y, np.arange(10))
        self.assertEqual(z["oracle"], 5)
        self.assertEqual(z["policies"]["benefit"]["harm"], 5)
        self.assertEqual(z["uniform_expected"], 5)

    def test_unchanged_accuracy_includes_double_errors(self):
        routes = m.schedule(self.z, self.starts, self.model)
        routes["stop"] = np.zeros(10, int)
        z = m.evaluate(routes, np.full(10, 2), -self.y, pair_vote(self.z), self.y, np.arange(10))
        self.assertEqual(z["policies"]["benefit"]["unchanged"], 5)
        self.assertEqual(z["policies"]["benefit"]["ties"], 5)

    def test_fallback_cannot_see_a_new_answer(self):
        routes = m.schedule(self.z, self.starts, self.model)
        with self.assertRaises(ValueError):
            m.evaluate(routes, np.zeros(10), self.y, -self.y, self.y, np.arange(10))

    def test_substitution(self):
        r = substitution(np.array([-1, -1, 1, -1]), np.array([-1, 1, -1, -1]),
                         np.array([1, -1, -1, 1]), np.array([2, 2, 1, 2]),
                         np.array([True, True, False, False]), np.ones(4))
        self.assertEqual((r["missed"], r["spared"]), (1, 1))
        self.assertEqual(r["called"], dict(n=2, gain=1, harm=1, net=0))

    def test_all_required(self):
        data = {k:{s:{"comparisons":{name:dict(net=5, positive=True)
                                     for name in ("error", "uncertain")}}
                   for s in m.STARTS} for k in ("q4", "q8", "iv")}
        self.assertTrue(m.gate(data)["passed"])
        data["q8"]["right"]["comparisons"]["uncertain"]["net"] = -1
        self.assertFalse(m.gate(data)["passed"])
