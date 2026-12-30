"""Synthetic MQ166 checks for orientation, training isolation and evaluation.

Run via unittest discovery. Uses no historical files.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq166_policy import features, solve, shuffled, split, blind
from mq166_reference import whitelist
from mq166_score import compare, nulls, shared
from mq166_audit import alternate_fit

same = np.testing.assert_array_equal
near = np.testing.assert_allclose


def small():
    # Two teachers and two held-out conflicts per fold, plus unaffected rows.
    ids = np.arange(20)
    fold = ids % 4
    train = ids < 8
    test = (ids >= 8) & (ids < 16)
    d = np.where(fold % 2, -1, 1)
    a = -d
    tool = np.where(train, np.where(ids < 4, d, a), 0)
    base = np.where(train, tool, a)
    mark = a[:, None]*np.ones((20, 2))
    direct = d[:, None]*np.where((ids % 8 < 4)[:, None], 3., .3)*np.ones((20, 2))
    return dict(h=a, mark=mark, direct=direct, a=a, d=d, base=base, tool=tool,
                branch=test, test=test, teach=train, kind=np.where(train, "depth", "original"),
                group=ids, prompt=ids, sha=ids, source=ids, fold=fold, part=np.repeat("hand", 20))


class Preferences(unittest.TestCase):
    def test_orientation_and_half_difference(self):
        m = np.array([[4, -2], [-4, 2.]])
        d = np.array([[-3, -5], [3, 5.]])
        same(features(m, d), [[1, 3, 4, 1]]*2)
        same(features(-m[:, ::-1], -d), features(m, d))

    def test_finite_shapes(self):
        m = np.ones((3, 2))
        self.assertRaises(ValueError, features, m, m[:, :1])
        self.assertRaises(ValueError, features, m*np.inf, m)
        self.assertRaises(ValueError, solve, m, np.zeros((3, 1)), m)

    def test_constant_training_column_never_uses_test_variance(self):
        x = np.full((3, 1), .7)
        pred, saved = solve(x, np.array([[1], [-1], [-1]]), np.array([[1e9], [-1e9]]))
        near(pred.ravel(), [-1/3]*2)
        same(saved["scale"], [0.])
        same(saved["weights"], [[0.]])

    def test_closed_form_matches_augmented_least_squares(self):
        rng = np.random.default_rng(190)
        x = rng.normal(size=(24, 4))
        y = rng.choice([-1, 1], size=(18, 7))
        actual, _ = solve(x[:18], y, x[18:])
        expected, _ = alternate_fit(x, np.arange(18), np.arange(18, 24), y)
        near(actual, expected, atol=1e-12)

    def test_shared_donor_distinct_interventions(self):
        t = np.array([1, 1, -1, 1, -1])
        d = np.array([-1, 1, -1, -1, 1])
        f = np.array([0, 0, 0, 1, 1])
        k = np.array([1, 1, 2, 1, 1])
        ix, p, q = shuffled(t, d, f, k, np.random.default_rng(17), 100)
        same(f[ix], np.tile(f, (100, 1)))
        same(k[ix], np.tile(k, (100, 1)))
        same(p.T, (t*d)[ix])
        same(q.T, t[ix]*d)
        self.assertTrue(np.any(p != q))
        same(ix[:, 2], np.repeat(2, 100))

    def test_teacher_choice_positive_means_direct(self):
        z = small()
        votes, sims, _, _ = blind(z, 0, draws=30)
        same(votes["weak"][8:12], z["d"][8:12])
        same(votes["weak"][12:], z["base"][12:])
        same(votes["weak"][:8], z["base"][:8])
        same(votes["prior"], z["base"])
        self.assertFalse(any(x[:, ~z["test"]].any() for x in sims.values()))

    def test_holding_out_blocks_training(self):
        z = small()
        before = blind(z, 1, 12)[2]["score_0"]
        z["tool"][z["fold"] == 0] *= -1
        z["direct"][[0, 4]] *= 1000
        after = blind(z, 1, 12)[2]["score_0"]
        same(before, after)

    def test_overlap_rejected(self):
        for key in ("source", "prompt", "group", "sha"):
            z = small()
            z[key] = z[key].copy()
            z[key][1] = z[key][8]
            self.assertRaises(ValueError, split, z, 0)

    def test_whitelist_exact_order(self):
        z = small()
        tr, te = split(z, 0)
        keys = np.arange(20).astype(str)
        same(whitelist(z, 0, tr, te, keys), keys[tr])
        self.assertRaises(AssertionError, whitelist, z, 0, tr[::-1], te, keys)
        keys[10] = keys[1]
        self.assertRaises(ValueError, whitelist, z, 0, tr, te, keys)

    def test_random_quota_by_fold(self):
        z = small()
        votes, sims, _, _ = blind(z, 1)
        for f in range(4):
            use = z["test"] & (z["fold"] == f)
            same(sims["uniform"][:, use].sum(1), np.ones(1000))
        y = z["base"].copy()
        y[8:12] *= -1
        stats = nulls(z, votes, sims, y, dict(hand=z["test"]))
        self.assertEqual(stats["uniform"]["exact"], 0)
        sims["uniform"][0, 8] = ~sims["uniform"][0, 8]
        self.assertRaises(ValueError, nulls, z, votes, sims, y, {})

    def test_fixes_harms_abstentions(self):
        result = compare(np.array([1, 0, -1, 1]), np.array([-1, 1, -1, 1]), np.ones(4))
        same([result[k] for k in ("n", "fixed", "harmed", "missing", "net")], [4, 1, 1, 1, 0])

    def test_distinct_conflict_sets(self):
        left, right = small(), small()
        right["test"] = right["test"].copy()
        right["test"][9] = False
        a = blind(left, 0, 8)[0]
        a["supervised"] = a["Full"]
        stats = shared(dict(q4=left, q8=right), dict(q4=a, q8=a), left["base"])
        self.assertEqual(stats["intersection"]["n"], 7)
        self.assertEqual(stats["union"]["n"], 8)
        self.assertEqual(stats["branch"]["common_wrong"]["weak"], 4)
