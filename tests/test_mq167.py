"""Synthetic MQ167 tests for signed lists, split isolation and paired scoring.

Run via unittest discovery. No historical data, answers, or model calls.
"""
from itertools import permutations, product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq167_policy import geometric, apply, solve, partition, STRATA
from mq167_fit import whitelist, learn, fold_prediction
from mq167_score import compare, slices, full_set
from mq167_audit import exhaustive, recount
from mq167_direction import oriented

same = np.testing.assert_array_equal


def synthetic():
    n = 4*len(STRATA)
    ids = np.arange(n)
    x = np.ones((n, 8), int)
    x[:, 0] = [int(k[0] == "depth") for k in STRATA]*4
    return dict(active=np.ones(n, bool), fold=ids//len(STRATA),
                part=np.array([k[1] for k in STRATA]*4), kind=np.array([k[0] for k in STRATA]*4),
                code=np.array(["up"]*n), x=x, full=np.ones((n, 3), int),
                **{k: ids.copy() for k in ("group", "source", "sha", "prompt")})


class TestSignedLists(unittest.TestCase):
    def test_thresholds_and_orientation(self):
        a = np.array([[0.]*7, [.035, -10, .15, .034, np.nan, -np.inf, -.1]])
        same(geometric(a), [1, -1, 1, 0, 0, 0, -1])
        same(geometric(a[::-1]), -geometric(a))

    def test_missing_goes_to_next(self):
        x = np.array([[0, 0], [-1, 1], [0, -1]])
        same(apply(x, ((0, -1), (1, 1))), [[-1, 0, 0], [0, -1, 1], [1, 1, -1]])

    def test_greedy_trap(self):
        x = np.array([[1, 0], [1, 0], [1, 0], [-1, 1], [-1, 1]])
        self.assertEqual(solve(x, np.ones(5)), (5, ((1, 1), (0, 1))))

    def test_equal_scores_and_unused_columns(self):
        self.assertEqual(solve(np.ones((2, 3)), np.array([1, -1])),
                         (1, ((0, 1), (1, 1), (2, 1))))

    def test_all_permutations_and_signs(self):
        rng = np.random.default_rng(12)
        for _ in range(8):
            x = rng.integers(-1, 2, size=(11, 4))
            y = rng.choice([-1, 1], len(x))
            score = -1
            for order in permutations(range(4)):
                for signs in product((1, -1), repeat=4):
                    rules = tuple(zip(order, signs))
                    hits = sum(next((s*v[j] for j, s in rules if v[j]), 0) == t
                               for v, t in zip(x, y))
                    if hits > score:
                        score, winner = hits, rules
            self.assertEqual(solve(x, y), (score, winner))
            total, alt = exhaustive(x, y)
            self.assertEqual((total, tuple(alt)), (score, winner))

    def test_bad_decisions_rejected(self):
        x = np.ones((1, 2), int)
        with self.assertRaises(ValueError):
            solve(x, np.array([0]))
        with self.assertRaises(ValueError):
            apply(x, ((0, -1), (0, 1)))
        with self.assertRaises(ValueError):
            learn(x, np.array([1]), np.zeros_like(x), np.array([0, 1]))

    def test_partition_checks_all_exclusions(self):
        for k in ("sha", "source", "group", "prompt"):
            z = synthetic()
            z[k][-1] = z[k][0]
            with self.assertRaises(ValueError):
                partition(z, 0)

    def test_training_keys_only(self):
        z = synthetic()
        tr, te = partition(z, 1)
        keys = np.arange(len(z["fold"]))
        same(whitelist(z, 1, tr, te, keys), tr)
        keys[te[0]] = keys[tr[0]]
        with self.assertRaises(ValueError):
            whitelist(z, 1, tr, te, keys)
        with self.assertRaises(AssertionError):
            whitelist(z, 1, te, tr, keys)

    def test_camera_only_in_depth(self):
        z = synthetic()
        tr, te = partition(z, 1)
        v, _ = fold_prediction(z, tr, te, np.ones(len(tr)))
        same(v[:, 0], [1, 1, 1, 0, 0])

    def test_main_ignores_question_signs(self):
        z = synthetic()
        tr, te = partition(z, 2)
        base, ref = fold_prediction(z, tr, te, np.ones(len(tr)))
        z["code"][:] = "xx"
        z["full"][:, :] = -1
        pred, rules = fold_prediction(z, tr, te, np.ones(len(tr)))
        same(base, pred)
        self.assertEqual(ref, rules)

    def test_direction_intervention(self):
        z = synthetic()
        tr, te = partition(z, 3)
        z["full"][::2, 1] = -1
        pred, _ = oriented(z, tr, te, -z["full"][tr, 1])
        same(pred[:, 2], -z["full"][te, 1])

    def test_drop_only_geometric_up(self):
        z = synthetic()
        z["code"][2] = "x"
        m = slices(z, z["full"])
        self.assertEqual(sum(m["no_up"]), 9)
        self.assertEqual(sum(m["no_foot"]), 12)
        same(m["same_column_same_sign"], z["active"])

    def test_original_misses_and_abstention(self):
        a, b, y = map(np.array, ([1, 0, -1, 1], [0, 1, 1, 0], [1, 1, -1, 1]))
        r = compare(y, a, b)
        self.assertEqual(r, recount(a, b, y))
        self.assertEqual((r["net"], r["fixed"], r["harmed"], r["missing"]), (2, 3, 1, 1))

    def test_shared_difference_is_counted_once(self):
        z = dict(active=np.array([True, False]), group=np.array([1, 1]),
                 votes=np.array([[1, 1, 1], [1, -1, 0]]))
        r = full_set(z, np.array([1, 1]), dict(fixed=np.array([-1, 0])))
        self.assertEqual(r["counts"], dict(Full=[2, 1, 1], fixed=[1, 0, 0]))
        self.assertEqual(r["changes"]["fixed"]["net"], 1)
        self.assertEqual(r["changes"]["fixed"]["ci_pp"], [50, 50])
