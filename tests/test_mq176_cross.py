"""Verify MQ176 alternative readouts, costs and small paired examples.

python -B -m unittest discover -s tests -p 'test_mq176_cross.py' -v
All cases use generated finite logits, artificial labels or supplied constants.
"""
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq176_audit import independent
from mq176_views import scores
from mq176_readout import recipe
from mq176_stats import compare, section, warnings


def calls(red, blue):
    out = {k:{"scores":np.zeros((2, 14))} for k in "LRB"}
    for k, margin in zip(("R", "B"), (red, blue)):
        out[k]["scores"][:, 10:12] = np.array(margin)[:, None]
    return out


def read(items, order):
    c, s, v = [np.stack(a) for a in zip(*(scores(t) for t in items), strict=True)]
    return recipe(c, s, v, order)


class Alternative(unittest.TestCase):
    def test_entire_grid(self):
        for h in (-1, 1):
            items = [calls(a[:2], a[2:]) for a in product((-1, 0, 1), repeat=4)]
            result, flags, _ = read(items, np.full(len(items), h))
            expected = [independent(dict(values=v), h) for v in items]
            np.testing.assert_array_equal(result, [v[0] for v in expected])
            np.testing.assert_array_equal(flags, [v[1] for v in expected])

    def test_all_slots(self):
        rng = np.random.default_rng(147)
        items = [{k:dict(scores=rng.normal(size=(2, 14))*120) for k in "LRB"} for _ in range(71)]
        order = rng.choice([-1, 1], size=len(items))
        result, flags, _ = read(items, order)
        for j, (values, h) in enumerate(zip(items, order, strict=True)):
            z, f, _, _ = independent(dict(values=values), int(h))
            np.testing.assert_array_equal(result[j], z)
            np.testing.assert_array_equal(flags[j], f)

    def test_fixed_palette_effect(self):
        p = calls([0, 2], [2, 0])
        p["R"]["scores"][0, 10:12] += 6
        p["B"]["scores"][0, 10:12] += 6
        y, flags, _ = read([p], np.ones(1, int))
        self.assertEqual(y.tolist(), [[0, -1, 1, 1, 1, 1]])
        self.assertEqual(flags.tolist(), [[False, True, False]])

    def test_fixed_target_effect(self):
        p = calls([5, 7], [2, 0])
        y, flags, _ = read([p], np.ones(1, int))
        self.assertEqual(y.tolist(), [[0, 1, 1, 1, -1, 1]])
        self.assertEqual(flags.tolist(), [[False, False, True]])

    def test_unresolved_is_not_disagreement(self):
        _, f, info = read([calls([0, 0], [2, 2])], np.ones(1, int))
        self.assertFalse(f[0, 1])
        self.assertEqual(info["RB"], {"oppose":0, "agree":0, "ties":1})

    def test_wrong_combination(self):
        with self.assertRaises(AssertionError):
            recipe(np.ones((1, 2)), np.zeros((1, 2, 2)), np.ones((1, 4)), np.ones(1))


class Effects(unittest.TestCase):
    def test_unanswered(self):
        r = compare(np.array([0, -1, 1]), np.array([-1, 0, 1]),
                    np.array([1, -1, -1]), np.array([4, 5, 6]), False)
        self.assertEqual((r["changed"], r["both_missed"], r["fixed"], r["harmed"]), (2, 2, 1, 0))

    def test_group_imbalance(self):
        r = compare(np.array([1, 1, 1]), np.array([-1, -1, -1]), np.ones(3),
                    np.array([0, 0, 1]), True)
        self.assertEqual((r["active"], r["p"]), (2, .5))
        self.assertEqual(r["interval_pp"], [100., 100.])

    def test_warnings(self):
        f = np.array([[False, True, True], [True, False, True], [False, False, False]])
        z = warnings(np.array([1, 0, -1]), np.ones(3), f)
        self.assertEqual(z["UV"], dict(marked=2, caught=1, false_alarm=1, missed=1))

    def test_joint(self):
        v = np.ones((4, 2, 7), int)
        v[0] = 0
        v[1] = -1
        v[2, 0] = -1
        z = section(v, np.ones(4), np.arange(4))
        self.assertEqual(z["joint"]["R"], dict(missed=2, explicit_wrong=1, both_correct=1))

    def test_bad_axis(self):
        with self.assertRaises(ValueError):
            section(np.ones((4, 7, 2)), np.ones(4), np.arange(4))
