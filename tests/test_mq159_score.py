"""MQ159 fixed-budget controls and independent replay safeguards."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq159_score import ranking, auc, differences
from mq159_replay import gate_check, independent
from mq159_gate import POLICIES, HEADS, review, actions, features


class Budget(unittest.TestCase):
    def test_by_fold_not_global(self):
        f = np.repeat(np.arange(4), 5)
        mask = np.arange(20) % 5 != 4
        s = np.arange(20) - 12.
        score = {"body": s, "other": -s, "tied": np.ones(20), "copy": np.ones(20)}
        take = (s > 0) & mask
        budgets = ranking(score, f, mask, take)
        chosen, prob, ks = budgets["50"]
        self.assertEqual(ks, [2]*4)
        np.testing.assert_array_equal(np.flatnonzero(chosen["body"]), [2, 3, 7, 8, 12, 13, 17, 18])
        np.testing.assert_array_equal(chosen["tied"], chosen["copy"])
        np.testing.assert_array_equal(prob, mask/2)
        np.testing.assert_array_equal(budgets["matched"][0]["body"], take)

    def test_empty_folds_and_no_use_of_ineligible(self):
        scores = {"body": np.array([2., -5., 2., 1.])}
        pool = np.array([0, 1, 0, 1], bool)
        chosen, _, ks = ranking(scores, np.array([0, 0, 0, 0]), pool,
                                pool & (scores["body"] > 0))["matched"]
        self.assertEqual(ks, [1, 0, 0, 0])
        np.testing.assert_array_equal(chosen["body"], [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            ranking(scores, np.arange(4), pool, ~pool)

    def test_auc_half_credit_and_fold_blocks(self):
        out = auc(np.array([0., 0., 3., 1., 99.]), np.array([0, 0, 1, 1, 2]),
                  np.ones(5, bool), np.array([1, -1, 1, -1, -1]))
        self.assertEqual(out, {"pairs": 2, "concordant": 1.5, "fraction": .75})

    def test_subset_denominator(self):
        a, b = np.array([1, 0, 1, 0]), np.array([0, 1, 1, 1])
        self.assertEqual(differences(a, b, np.array([1, 0, 1, 1], bool)),
                         dict(n=3, correct=2, fixed=1, harmed=1, net=0))

    def test_replica_catches_tampering(self):
        rng = np.random.default_rng(124)
        c = rng.normal(size=(43, 2))
        m = rng.normal(size=(43, len(HEADS)))
        labels = rng.choice([-1, 1], size=30)
        a, b = c[30:], m[30:]
        val, rec = review(c[:30], m[:30], labels, a, b)
        _, eligible, design = features(a, b)
        _, _, other = independent(a, b)
        for k in POLICIES:
            np.testing.assert_allclose(design[k], other[k][:, 1:], atol=1e-14)
        store = dict(estimates=val, action=actions(eligible, val))
        args = c[:30], m[:30], labels, a, b, store, rec
        self.assertLess(gate_check(*args), 1e-10)
        store["action"][0, 1] ^= True
        with self.assertRaises(AssertionError):
            gate_check(*args)
