"""MQ80 counterexamples for geometry controls, withheld folds and decision gates.

python -B -m unittest discover -s tests -p 'test_mq80*.py' -v
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq80_depth import controls, CUES
from mq80_score import deployment, logo, decide, shuffle, contrast
from mq80_recount import check


def views(im):
    return np.stack((im, im[:, ::-1])).astype(np.float32)


class MapTests(unittest.TestCase):
    def test_ground(self):
        z = views(np.tile(np.arange(30)[:, None], (1, 72)))
        d = controls(z, [(12, 6), (41, 20)])
        self.assertGreater(d["count"], 0)
        self.assertEqual([d[k] for k in ("C", "low", "shift", "row", "local")], [1, 1, 1, 1, 0])

    def test_opposite_patch(self):
        im = np.tile(np.arange(30)[:, None], (1, 72))
        im[5:8, 11:14] = 50
        d = controls(views(im), [(12, 6), (41, 20)])
        self.assertEqual([d[k] for k in ("C", "shift", "row", "local")], [-1, 1, 1, -1])

    def test_mirror_conflict(self):
        z = views(np.tile(np.arange(30), (22, 1)))
        z[1] = z[0]
        d = controls(z, [(7, 8), (22, 8)])
        self.assertEqual((d["C"], d["low"]), (0, 0))

    def test_no_wrap(self):
        z = views(np.arange(36).reshape(9, 4))
        d = controls(z, [(.3, 1), (3.9, 7)])
        self.assertEqual([d[k] for k in ("shift", "count", "row", "local")], [0]*4)
        self.assertEqual(d["C"], 1)

    def test_recheck_boundaries(self):
        rng = np.random.default_rng(400)
        for h, w in ((30, 41), (200, 202), (117, 500)):
            for xy in [[(0, 0), (w-.2, h-.3)], [(1.5, 8), (8.5, 3)], [(4, 4), (20, 4)]]:
                z = rng.normal(size=(2, h, w)).astype(np.float32)
                d = controls(z, xy)
                self.assertEqual(check(z, xy), {k:d[k] for k in ("shift","count","row","local","C")})

    def test_invalid(self):
        for z in [np.ones((2, 10, 15)), np.full((2, 10, 15), np.nan)]:
            with self.assertRaises(ValueError):
                controls(z, [(3, 5), (2, 5)])


class ScoreTests(unittest.TestCase):
    def test_fold_isolation(self):
        x = np.array([[1., 1.], [1., 1.], [1., -1.], [1., -1.]])
        groups = np.array([1, 1, 2, 3])
        labels = np.array([1, 1, 1, -1])
        fallback = np.array([-1, 1, 1, 1])
        p, w = logo(x, labels, groups, fallback)
        labels[:2] *= -1
        q, other = logo(x, labels, groups, fallback)
        np.testing.assert_array_equal(w[:2], other[:2])
        np.testing.assert_array_equal(p[:2], q[:2])
        np.testing.assert_array_equal(p[:2], fallback[:2])
        self.assertFalse(np.allclose(w[2:], other[2:]))

    def test_single_group(self):
        with self.assertRaises(ValueError):
            logo(np.eye(3), np.ones(3), np.zeros(3), np.ones(3))

    def test_one_dominant_group(self):
        v = contrast(np.ones(5), -np.ones(5), np.array([1,1,1,1,-1]),
                     np.array([1,1,1,1,2]), np.ones(5,bool))
        self.assertEqual((v["net"], v["min_without_group"], v["disagree_groups"]), (3, -1, 2))

    def test_no_exchange(self):
        d = dict(part=np.array(["leg", "leg"]), category=np.array(["s", "s"]),
                 disp=np.array([.05, .06]), low=np.array([1,1]), C=np.array([-1,1]),
                 group=np.arange(2))
        v, _ = shuffle(d, np.array([-1, 1]), np.ones(2, bool), reps=30)
        self.assertEqual((v["changed_max"],v["mean"],v["at_least"]), (0, 1, 30))

    def test_fallback_and_identity(self):
        d = dict(ix=np.array([2,3,0]), mult=np.array([-1,1,0]))
        d.update({k:np.array([1,0,-1]) for k in CUES})
        y = np.ones(5, int)
        scores, pred = deployment(d, y, y, np.arange(5))
        np.testing.assert_array_equal(pred["C"], [1,1,-1,1,1])
        self.assertEqual(scores["C"]["request"]["harm"], 1)

    def test_all_conditions(self):
        v = dict(net=4, disagree_groups=6, min_without_group=2, ci=[1, 5])
        low = dict(common=v, rare=v, one=v)
        tools = dict(row=v, shift=v)
        self.assertTrue(decide(low, tools, tools)["proceed"])
        self.assertFalse(decide(low, tools, {})["proceed"])
        self.assertFalse(decide(low, tools, dict(shift=v, row={"net":0}))["proceed"])
        v["ci"][0] = 0
        self.assertFalse(decide(low, tools, tools)["proceed"])


if __name__ == "__main__":
    unittest.main()
