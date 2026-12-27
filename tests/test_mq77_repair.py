"""Synthetic checks for MQ77 tie, ceiling, leakage and attribution invariants.

Run python -B -m unittest discover -s tests -p 'test_mq77*.py' -v.
"""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq77_policy import bound, controls, first, order, sign, state, table, transfer
from mq77_factor import cells, compare, coupled
from mq77_score import evaluate


class Routes(unittest.TestCase):
    def test_prompt_orientation(self):
        raw = np.zeros((2, 2, 10))
        raw[0, 0, 8:10] = 2
        raw[0, 1, 6:8] = 5
        raw[1, :, 1] = [1, 3]
        np.testing.assert_allclose(order(raw), [[2, 5], [0, 0]])
        np.testing.assert_allclose(order(raw, True), [[0, 0], [1, -3]])
        np.testing.assert_equal(sign(np.array([0., 1e-13, -2e-12])), [0, 0, -1])

    def test_ceilings_by_enumeration(self):
        v = np.array([[1., 2.], [-1., 1.], [1., -2.], [2., 1.], [-2., 1.], [1., 1.]])
        a = np.array([[1, -1], [-1, 1], [-1, 1], [1, 1], [0, 1], [-1, -1]])
        c = state(v)
        for target in itertools.product((-1, 1), repeat=len(v)):
            y = np.array(target)
            z = bound(v, a, y, np.arange(len(y)))
            best = max(int((a[np.arange(len(y)), np.array(rule)[c]] == y).sum())
                       for rule in itertools.product((0, 1), repeat=4))
            self.assertEqual(z["fixed"] + z["extra_cell"], best)
            self.assertEqual(z["fixed"] + z["extra_photo"], int((a == y[:, None]).any(1).sum()))

    def test_isolation(self):
        old = np.ones((8, 2))
        pairs = np.tile([-1, 1], (8, 1))
        group = np.repeat([1, 2], 4)
        a, b, _ = transfer(old, pairs, np.ones(8), group, old)
        y = np.where(group == 1, -1, 1)
        x, z, _ = transfer(old, pairs, y, group, old)
        np.testing.assert_equal(a[group == 1], x[group == 1])
        self.assertFalse(x[group == 2].any())
        self.assertTrue(b.all())
        self.assertFalse(z.any())
        net, size = table(old, pairs, y)
        self.assertEqual((net[0], size[0]), (0, 8))

    def test_second_observations_hidden(self):
        a = np.array([[1., -3.], [2., -4.], [3., 6.]])
        order_ = np.array([1, 0, 1])
        def route(x):
            return controls(np.stack([first(x, order_), np.ones(3)], axis=1))
        b = a.copy()
        b[np.arange(3), 1-order_] *= -100
        for k, mask in route(a).items():
            np.testing.assert_array_equal(mask, route(b)[k])

    def test_calls(self):
        vis = np.array([[3., -2.], [-1., 2.], [1., 3.], [-4., -1.]])
        d = dict(y=np.array([1, 1, 1, -1]), noun=np.array(["a", "b", "b", "c"]),
                 answers=sign(vis), usual=np.ones((4, 2)), hash=np.tile([6, 8], (4, 1)))
        result = evaluate(d, vis, controls(vis), "hash")
        self.assertEqual(result["scores"]["margin"]["correct"], 4)
        self.assertEqual(result["scores"]["margin"]["logical"], 12)
        self.assertEqual(result["scores"]["A"]["without_probe"]["logical"], 8)
        self.assertEqual(result["scores"]["margin"]["tokens"], 28)


class Coupling(unittest.TestCase):
    def test_intermediate_flips(self):
        a = np.array([1, 1, -1, -1])
        h = np.array([1, -1, 1, -1])
        y, ref = np.ones(4), np.ones(4)
        counts, good, bad = cells(a, h, y, ref)
        self.assertEqual(list(counts.values()), [1, 1, 1, 1, 0])
        _, new_good, new_bad = cells(-a, -h, y, ref)
        np.testing.assert_equal(good, new_bad)
        np.testing.assert_equal(bad, new_good)
        _, alt, alt_bad = cells(a, h, y, -ref)
        np.testing.assert_equal(alt, new_good)
        np.testing.assert_equal(alt_bad, new_bad)

    def test_shared_bounds(self):
        gen = np.random.default_rng(27)
        y, h, a, b, c, d = gen.choice([-1, 1], size=(6, 7))
        _, ga, ba = cells(a, b, y, h)
        _, gb, bb = cells(c, d, y, h)
        for k in range(8):
            scores = []
            for permutation in itertools.product([-1, 1], repeat=len(h)):
                if permutation.count(-1) <= k:
                    ref = h * permutation
                    scores.append(int(cells(c, d, y, ref)[1].sum() - cells(a, b, y, ref)[1].sum()))
            self.assertEqual(coupled(ga, ba, gb, bb, k)["bounds"], [min(scores), max(scores)])

    def test_remove_group_together(self):
        result = compare([1, 1, 0], [0, 0, 1], ["a", "a", "b"])
        self.assertEqual(result["leave_one_noun"], [-1, 2])
        np.testing.assert_allclose(result["ci"], [-100, 100])

    def test_missing_mapping(self):
        counts, good, bad = cells(np.array([1, 1]), np.array([-1, 0]),
                                   np.ones(2), -np.ones(2))
        self.assertEqual(counts["missing"], 1)
        self.assertEqual((int(good.sum()), int(bad.sum())), (1, 0))
