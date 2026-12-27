"""Synthetic placement, routing, fallback, grouping and threshold tests.

python -B -m unittest discover -s tests -p 'test_mq78*.py' -v
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq78_agent import decide, POLICIES
from mq78_match import geometry, paired, ring
from mq78_score import transition, common, agent_gate, metrics


def inputs():
    return dict(a=np.array([[1., 2.]]), b=np.array([[3., -4.]]), h=np.array([1]),
                g=np.array([1]), changed=np.array([True]), direct=np.array([[-1., -2.]]),
                single=np.array([0]))


class Agent(unittest.TestCase):
    def test_two_orders(self):
        z = decide(**inputs())
        self.assertEqual([z[k].item() for k in POLICIES], [1, -1, -1, 1, 1])

    def test_exchange_permutation(self):
        z = inputs()
        first = decide(**z)
        z.update(b=-z["b"][:, ::-1], g=-z["g"])
        second = decide(**z)
        for k in POLICIES:
            np.testing.assert_array_equal(first[k], second[k])

    def test_unchanged_pixels(self):
        d = inputs()
        d["changed"][:] = False
        z = decide(**d)
        self.assertEqual([z[k].item() for k in POLICIES], [1]*5)
        d["b"] *= -100
        self.assertEqual(decide(**d)["X0"].item(), 1)

    def test_missing(self):
        d = inputs()
        d["h"][:] = 0
        with self.assertRaises(ValueError):
            decide(**d)
        d["changed"][:] = False
        for s, cost, ans in [(0, 2, -1), (1, 0, 1)]:
            d["single"][:] = s
            z = decide(**d)
            self.assertTrue(all(z[k].item() == ans for k in POLICIES))
            self.assertEqual(z["calls"].item(), cost)

    def test_tie_validation(self):
        d = inputs()
        d["b"][0, 1] = -1.
        self.assertEqual(decide(**d)["X0"].item(), 0)
        d["a"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            decide(**d)

    def test_extra_cost(self):
        d = decide(**inputs())
        report, masks = metrics(d, np.array([1]), np.array(["one"]), None)
        self.assertEqual(report["changed"]["calls"], 2)
        self.assertEqual(report["all"]["pooled_calls"], 4)
        self.assertEqual(common([d, d], masks, np.array([-1]))["all"]["both_BV_wrong"], 0)


class Match(unittest.TestCase):
    def test_geometry_and_ambiguous(self):
        a = [[0., 0.], [2., 20.]]
        b = [[0., 20.], [2., 0.]]
        z = geometry(a, b, (100, 100), -1)
        self.assertEqual((z["mapped"], z["swap"]), (1, 1))
        self.assertAlmostEqual(z["error"], 2/np.sqrt(404))
        self.assertIsNone(geometry([[0, 0], [2, 0]], [[1, -1], [1, 1]], (40, 40), 1))

    def test_geometry_scale(self):
        a = [[0., 0.], [20., 0.]]
        b = [[0., 10.], [20., 10.]]
        self.assertEqual(geometry(a, b, (100, 100), 1)["error"], .5)
        self.assertEqual(ring(a, (100, 100)), ring(b, (100, 100)))
        self.assertNotEqual(ring(a, (100, 100)), ring([[0., 0.], [2., 0.]], (100, 100)))

    def test_identity_cancellation(self):
        v = dict(points=[[0, 1], [20, 1]], size=(40, 40), sha="im", name="x")
        old = dict(i=0, noun="x", side=1, target=1, left=0, pose=1, action=1)
        raw = dict(available=True, swap=0, located=True, identity_ok=False, answer=1)
        newer = dict(noun="x", truth=1, R=raw, F=dict(available=False, answer=0))
        d = inputs()
        d.update(a=-d["a"], h=-d["h"], g=np.array([0]), changed=np.array([False]))
        z = decide(**d)
        z["index"] = np.array([[0], [-1]])
        q = paired([v], [dict(v, i=0)], [old], [newer], z)
        self.assertEqual((z["B"][0], q["given"][0]), (1, -1))
        self.assertEqual((q["act"][0], q["gact"][0]), (-1, 1))
        old["pose"] = 0
        with self.assertRaises(ValueError):
            paired([v], [dict(v, i=0)], [old], [newer], z)

    def test_denominators(self):
        mask = np.ones(5, bool)
        r = transition(np.array([1, 1, -1, 0, 0]), np.array([-1, 1, 1, -1, 1]),
                       np.ones(5), np.array([1, 2, 3, 1, 3]), mask)
        self.assertEqual([r[k] for k in ("ok", "gain", "harm", "wrong", "gained_groups")],
                         [1, 2, 1, 1, 1])
        self.assertEqual(r["ties"], [2, 0])
        self.assertEqual(r["leave_group_net"], [-1, 2])

    def test_both_palettes_matter(self):
        counts = {"n": 609, "X0": dict(net=12, after=21), "X1": dict(net=13, after=22),
                  "V": dict(net=1, after=10)}
        m = {k: counts for k in ("all", "hand", "lower")}
        z = agent_gate(m, m)
        self.assertFalse(z["X0"]["overall"])
        self.assertTrue(z["X1"]["overall"])
