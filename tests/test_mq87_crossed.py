"""MQ87 tests for allocation, physical coordinates, shortcut controls and stopping."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq87_select import match, cell, shuffle, priority
from mq87_fetch import conflict
from mq87_decode import decide
from mq87_score import blocks, paths, gates, statistics
from mq87_check import reconstruct
from mq87_views import rotation
from mq77_policy import order, sign


class Sampling(unittest.TestCase):
    def pool(self):
        return [dict(sha=f"{name}-{a}-{h}", person=0, noun=name, y=a^h, h=h)
                for name in ("a", "b") for a, h in itertools.product((0, 1), repeat=2)]

    def test_augmenting_path(self):
        pool = self.pool()
        # Three flexible slots draw from shared images. Greedy may exhaust the last.
        flexible = []
        for i, labels in enumerate((("A", "B"), ("A", "C"), ("A", "C"))):
            for name in labels:
                flexible.append(dict(pool[i], sha=name))
        rows = match(pool[3:]+flexible)
        self.assertEqual(len({r["sha"] for r in rows}), 8)
        self.assertEqual(next(r["sha"] for r in rows if cell(r) == 0 and r["noun"] == "a"), "B")

    def test_input_order_and_seed_separation(self):
        rows = self.pool()
        self.assertEqual(match(rows), match(rows[::-1]))
        self.assertEqual(match(rows), sorted(rows, key=shuffle))
        self.assertNotEqual(shuffle(rows[0]), priority(rows[0]))

    def test_cannot_drop_a_lost_cell(self):
        with self.assertRaises(ValueError):
            match(self.pool(), {"a-0-1"})

    def test_near_threshold(self):
        a = dict(sha="1", size=[10, 10], raw="0", bits=0)
        b = dict(a, sha="2", raw="1", bits=31)
        self.assertTrue(conflict(a, b))
        self.assertFalse(conflict(a, dict(b, bits=63)))
        self.assertTrue(conflict(a, dict(b, bits=63, raw="0")))

    def test_duplicate_or_missing_slot(self):
        with self.assertRaises(AssertionError):
            blocks(np.array([1]*4), np.array([1, 1, 2, 3]))
        with self.assertRaises(ValueError):
            blocks(np.array([1, 1, 1]), np.arange(3))


class Physical(unittest.TestCase):
    def test_crossed_position(self):
        for a, h in itertools.product((-1, 1), repeat=2):
            z = {k: np.array([a]) for k in "NREL"}
            d = decide([3], [h], [-h], [1], z)
            self.assertEqual(d["N"][0], a*h)
            self.assertEqual(d["F"][0], -a)
            self.assertEqual(d["J"][0], -a*h)
            self.assertEqual(d["B"][0], 1)

    def test_missing_and_single(self):
        d = decide([-1, 1, 2, 0], [0]*4, [0]*4, [1, -1, 0, 1],
                   {k: np.zeros(4) for k in "NREL"})
        for k in "NRELFBJ":
            np.testing.assert_array_equal(d[k], [-1, 1, 0, 1])
        np.testing.assert_array_equal(d["D"], [1, -1, 0, 1])

    def test_no_missing_mapping(self):
        with self.assertRaises(ValueError):
            decide([3], [0], [1], [1], {k: np.ones(1) for k in "NREL"})

    def test_rotation(self):
        self.assertEqual({rotation(i, True)[0] for i in range(5)}, set("DNREL"))
        self.assertEqual(rotation(3, False), ("D",))

    def test_action_and_identity_can_cancel(self):
        d = dict(wrist=np.array([-1]), elbow=np.array([1]))
        for k in "NREL":
            d[k] = np.array([1])
            d["action_"+k] = np.array([-1])
        r = paths(d, np.ones(1), np.ones(1), np.array([True]), np.array([True]))
        self.assertEqual(r["matched"]["agents"]["N"],
                         dict(action=0, both=0, cancel=1, correct=1, tie=0))

    def test_raw_color_recount(self):
        rng = np.random.default_rng(312)
        for _ in range(25):
            z = rng.normal(size=(5, 2, 10))
            scores = {"arms": {k: dict(scores=v.tolist()) for k, v in zip("DNREL", z)}}
            joints = [[5, 6, 1]]*7+[[4, 4, .5], [9, 6, .8], [8, 3, .9], [2, 2, .6]]
            d, (m, _) = reconstruct(scores, joints, [10, 10])
            self.assertEqual(m, -1)
            for k, a in zip("DNREL", z):
                guess = int(sign(order([a], choice=k == "D").mean()))
                self.assertEqual(d[k], guess if k == "D" else -guess)


class Screening(unittest.TestCase):
    def test_two_factor_shortcuts(self):
        grid = np.arange(4).reshape(1, 4)
        truth = np.array([0, 1, 1, 0])
        for pred in ([0, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1]):
            m = statistics(truth == pred, grid)
            self.assertEqual((m["correct"], m["all_four"]), (2, 0))

    def test_conditional_pairs(self):
        grid = np.arange(4).reshape(1, 4)
        for i, kind in enumerate(("order", "action", "both")):
            b = np.zeros(4, bool)
            b[0] = b[i+1] = True
            v = statistics(b, grid)["paired"]
            self.assertEqual(v[kind], 1)
            self.assertEqual(sum(v.values()), 1)

    def test_ties_fail_strict_gate(self):
        comparisons = {"N-"+k: dict(net=2, omit_min=1, ci=[.01, 5]) for k in "DBFELJ"}
        comparisons["R-E"] = dict(net=1)
        z = dict(effects=comparisons, agents=dict(
            N=dict(paired=dict(action=2, order=2), all_four=1),
            E=dict(paired=dict(action=1, order=1), all_four=1)))
        self.assertTrue(all(gates(z).values()))
        comparisons["N-E"]["ci"][0] = 0
        comparisons["R-E"]["net"] = 0
        self.assertFalse(gates(z)["interval"])
        self.assertFalse(gates(z)["rename"])


if __name__ == "__main__":
    unittest.main()
