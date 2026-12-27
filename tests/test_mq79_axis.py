"""Synthetic invariance, missingness and bound tests for the MQ79 training audit.

python -B -m unittest discover -s tests -p 'test_mq79*.py' -v
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq79_axis import audit, bounds, decide, distance, visual
from mq79_prepare import parse, heading
from mq79_scope import unilateral
from mq79_score import apply, pairs
from mq79_recount import inverse


def example():
    return dict(view=np.array([[[1, -1], [-1, 1]], [[1, -1], [-1, 1]],
                               [[1, -1], [-1, -1]], [[1, 1], [-1, -1]]], float),
                camera=np.array([[1, 1], [1, -1], [1, 1], [-1, -1]]),
                vertical=np.array([-1., 1., 2., 0.]), head=np.array([-1, 1, 0, 1]),
                axis=np.array([1, 2, 1, 0]), polarity=np.array([1, -1, 1, 0]),
                h=np.array([1, -1, 1, 1]))


class Probe(unittest.TestCase):
    def test_prior_and_padding(self):
        z = np.zeros((2, 4, 2))
        z[0, :, 1] = [7, 1, 3, 5]
        z[1, :, 1] = [1, 7, 5, 3]
        m = visual(z)
        np.testing.assert_array_equal(m, [[3, -1], [-3, 1]])
        z[..., 1] += 33
        np.testing.assert_array_equal(visual(z), m)
        z[1, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            visual(z)

    def test_depth_flips_edges(self):
        pts = [[.1, 0.], [7.9, 4.9]]
        a = np.tile(np.arange(8.), (5, 1))
        b = a[:, ::-1]
        np.testing.assert_array_equal(distance(np.array([a, b]), pts), [6, 6])
        self.assertEqual(inverse(b, pts, True), 1)
        with self.assertRaises(ValueError):
            distance(np.stack((a,b)), pts[::-1])

    def test_head_needs_face(self):
        pts = [[1., 2., .9]]*5
        pts[0] = [3., 2., 1.]
        self.assertEqual(heading(pts, (8, 6)), 1)
        pts[4] = [0., 1., .49]
        self.assertEqual(heading(pts, (8, 6)), 0)

    def test_abstain(self):
        for q in ("Which leg is about to step forward?", "Which hand is behind?",
                  "Which foot of the middle skier is in front of the board?",
                  "Which foot behind him is moving forward?"):
            self.assertEqual(parse(q)[:2], (0,0))

    def test_polarity(self):
        self.assertEqual(parse("Which foot is BEHIND the skateboard?"), (2,-1,"board"))
        self.assertEqual(parse("Which foot is stepping forward?"), (2,1,"step"))
        self.assertEqual(parse("Which leg is extended forward?"), (1,1,"person"))


class Gates(unittest.TestCase):
    def test_counterfactual(self):
        z = decide(**example())
        np.testing.assert_array_equal(z["semantic"], [1,-1,0,0])
        np.testing.assert_array_equal(z["swapped"], [-1,1,0,0])
        np.testing.assert_array_equal(z["C"], [1,0,0,0])
        np.testing.assert_array_equal(unilateral(z)["semantic"], [1,-1,1,0])

    def test_frame_transport(self):
        x = example()
        p = decide(**x)
        x.update(h=-x["h"], view=-x["view"], camera=-x["camera"], head=-x["head"])
        q = decide(**x)
        for name in ("semantic", "swapped", "H", "T", "C", "head"):
            np.testing.assert_array_equal(p[name], q[name])

    def test_retention(self):
        z = decide(**example())
        z["ix"] = np.array([2, 1, 3, 4])
        old = {k:-np.ones(5) for k in ("M","F","D")}
        r = apply(z, old)
        np.testing.assert_array_equal(r["semantic"], [-1,-1,1,-1,-1])
        np.testing.assert_array_equal(old["M"], -np.ones(5))

    def test_cell_bound_exhaustive(self):
        for n in range(1, 7):
            for k in range(n+1):
                a = np.array([1]*k+[2]*(n-k))
                ceilings = bounds(a, np.ones(n, bool))
                votes = np.array(list(product([1,2], repeat=n)))
                best = np.maximum((votes == 1).sum(1), (votes == 2).sum(1))
                self.assertEqual(ceilings["any_route"], (n-best).max())
                self.assertEqual(ceilings["semantic"], ((votes == a).sum(1)-best).max())

    def test_group_eligibility(self):
        z = decide(**example())
        z.update(one=np.ones(4, bool), frequent=np.zeros(4, bool))
        a = audit(z, np.array([0, 0, 0, 1]), np.array(["person"]*4))
        self.assertFalse(a["gate"])
        self.assertEqual(a["rows"]["all"]["counts"]["reverse"], {"n":2, "groups":1})
        with self.assertRaises(ValueError):
            bounds(np.array([0,1]), np.ones(2, bool))

    def test_group_interval(self):
        y = np.ones(4)
        o = pairs(np.array([1, -1, 1, -1]), -y, y, np.array([1,1,2,2]), y == 1, True)
        self.assertEqual(o["ci"], [50., 50.])
        self.assertEqual(o["gain"], 2)
