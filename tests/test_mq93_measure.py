"""Synthetic CPU tests for MQ93 access, eligibility, kernels and decisions.

python -B -m unittest discover -s tests -p 'test_mq93*.py' -v
These fixtures use no archived responses or question labels.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq93_prepare import counts, evidence, enough, paid, split_audit, THRESHOLDS
from mq93_kernel import lexical, grams, geometry, shuffle, normalized, crossfit, solve
from mq93_fit import canonical
from mq93_score import gates, oracle
from mq93_check import text_kernel, linear


class InputTests(unittest.TestCase):
    def test_missing_and_small(self):
        a = np.zeros((1, 2, 7))
        a[0, 1] = [.2, 9., .1, np.nan, .001, 0., -.1]
        np.testing.assert_equal(evidence(a), [[.2, 0., 0., 0., 0., 0., -.1]])
        self.assertEqual(evidence(a, False)[0, 1], 9.)

    def test_exact_cut(self):
        v = np.array([[THRESHOLDS, np.zeros(7)]])
        np.testing.assert_equal(evidence(v)[0], -THRESHOLDS)
        np.testing.assert_equal(evidence(v[:, ::-1])[0], THRESHOLDS)

    def test_one_vote_per_axis(self):
        d = np.zeros((5, 7))
        d[0, :2], d[1, 0], d[2, :3], d[3, :2] = [1, 2], 1, [-1, 0, 1], [-1, 2]
        a = counts(d, np.array([0, 0, 1, 1, 2]), np.ones(len(d), bool))
        self.assertEqual((a["at_least_two"], a["opposite"], a["groups"]), (3, 2, 1))

    def test_eligibility_requires_folds(self):
        c = {k: dict(groups=n) for k, n in zip(("all", "hand", "foot", "leg", "rest"), (40, 10, 10, 3, 20))}
        c.update({"fold_"+str(k): dict(groups=1) for k in range(4)})
        self.assertTrue(enough(c))
        c["fold_0"]["groups"] = 0
        self.assertFalse(enough(c))

    def test_eligibility_requires_nonfrequent(self):
        c = {k: dict(groups=100) for k in ("all", "hand", "leg", "foot", "rest")}
        c.update({"fold_"+str(k): dict(groups=1) for k in range(4)})
        c["rest"]["groups"] = 19
        self.assertFalse(enough(c))

    def test_historical_budget(self):
        calls = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], bool)
        v = paid(np.array([[np.nan, 3], [-1, 2], [np.nan]*2]), np.array([-1, 1, 0]),
                 np.array([1, 0, 1]), calls)
        np.testing.assert_equal(v, [3, .5, 0])

    def test_unpaid_second_not_visible(self):
        def observe(x):
            return paid(np.array([[1., x]]), np.array([-1]), np.array([0]),
                        np.array([[1, 0, 0]], bool))
        np.testing.assert_equal(observe(1e5), observe(-1e5))

    def test_mixed_routes(self):
        with self.assertRaisesRegex(ValueError, "payment"):
            paid(np.ones((1, 2)), np.array([1]), np.array([1]), np.ones((1, 3), bool))

    def test_split_guard(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            split_audit(dict(group=[1, 2, 1]), [0, 1, 2])

    def test_duplicate_cache(self):
        public = [dict(question="cup", options=["A. Left", "B. Right"]) for _ in range(3)]
        public[1]["options"] = ["A.Left", "B.Right"]
        np.testing.assert_equal(canonical(public, [2, 1, 0]), [2, -1, 2])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(93)
        self.q = ["Which hand holds the bag?", "Which FOOT is raised?", "Which hand holds the bag?",
                  "Which hand holds a cup?"]
        self.f = np.repeat(np.arange(4), 8)
        self.p = np.tile(np.repeat(["hand", "foot"], 4), 4)
        self.n = len(self.f)
        self.ids = np.arange(self.n)
        self.order = shuffle(self.f, self.p, self.ids, self.ids)
        self.y = self.rng.choice([-1, 1], self.n)
        self.h = self.rng.choice([-1, 1], self.n)
        self.d = self.rng.normal(size=(self.n, 7))
        self.m = self.rng.normal(size=self.n)
        self.cache = self.rng.normal(size=(self.n, 8))
        self.kernel = lexical([str(i)+" some action" for i in self.ids])

    def test_text_kernel(self):
        x = lexical(self.q)
        np.testing.assert_allclose(x, text_kernel(self.q), atol=1e-12)
        np.testing.assert_allclose(x[0], x[2], atol=1e-12)
        self.assertGreater(x[0, 3], x[0, 1])
        self.assertGreater(np.linalg.eigvalsh(x)[0], -1e-10)

    def test_punctuation(self):
        self.assertEqual(grams("Heel is raised"), grams("HEEL... is raised?!"))
        with self.assertRaises(ValueError):
            grams("??")

    def test_scramble(self):
        o = self.order
        np.testing.assert_equal(self.f[o], self.f)
        np.testing.assert_equal(self.p[o], self.p)
        np.testing.assert_equal(np.sort(o), self.ids)
        self.assertFalse((o == self.ids).any())

    def test_invalid_block(self):
        with self.assertRaisesRegex(ValueError, "permutation"):
            shuffle(np.zeros(4), np.ones(4), self.ids[:4], np.array([5, 5, 5, 2]))

    def test_scale_is_training_only(self):
        q = self.cache.copy()
        seen = self.f < 3
        before = normalized(q, seen)
        q[~seen] += 100
        np.testing.assert_allclose(before[seen], normalized(q, seen)[seen])

    def test_unpenalized_motion(self):
        a, w = solve(np.eye(5), self.y[:5].astype(float), self.y[:5])
        self.assertAlmostEqual(a, 1.)
        np.testing.assert_allclose(w, 0.)

    def test_joint_system(self):
        train = self.f < 3
        q, s = self.cache[train], self.cache[~train]
        y, m, t = self.y[train], self.m[train], self.m[~train]
        k = q @ q.T
        a, w = solve(k, m, y)
        alt = linear(k, s @ q.T, y, (m, t))
        np.testing.assert_allclose(alt, a*t+s @ q.T @ w, atol=1e-10)
        self.assertAlmostEqual(float(w @ m), 0.)

    def predict(self, y, flip=1):
        valid = self.ids != 3
        return crossfit(self.kernel, geometry(self.d*flip, self.h*flip), self.m,
                        self.h*flip, self.f, self.order, valid, self.cache, y)[0]

    def test_held_labels(self):
        a = self.predict(self.y)
        b = self.predict(self.y*np.where(self.f == 3, -1, 1))
        for k in a:
            np.testing.assert_equal(a[k][self.f == 3], b[k][self.f == 3])

    def test_candidate_reversal(self):
        a, b = self.predict(self.y), self.predict(self.y, -1)
        np.testing.assert_allclose(a["I"], b["I"])
        np.testing.assert_allclose(a["F"], -b["F"])

    def test_nontemplate_fallback(self):
        for k, v in self.predict(self.y).items():
            if k in "VOZ":
                self.assertEqual(v[3], self.m[3])

    def test_ceiling_restricted(self):
        d = np.array([[0, 0], [-1, 0], [1, -1], [-1, 0]])
        z = oracle(d, np.ones(4), -np.ones(4), np.ones(4), np.array([1, 1, 1, 0], bool))
        self.assertEqual([z[k] for k in ("no_measurement", "only_same", "recoverable")], [1, 1, 1])

    def test_no_subgroup_rescue(self):
        diffs = {k: {b: dict(net=1, lower_positive=True) for b in ("S", "M")}
                 for k in ["all", "rest", "hand", "leg", "foot"]}
        self.assertTrue(gates(diffs)["keep"])
        diffs["hand"]["S"]["net"] = -1
        self.assertFalse(gates(diffs)["keep"])
        diffs["hand"]["S"]["net"] = 0
        diffs["all"]["M"]["lower_positive"] = False
        self.assertFalse(gates(diffs)["keep"])


if __name__ == "__main__":
    unittest.main()
