"""MQ69 synthetic checks. Run unittest discover -s tests -p 'test_mq69*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq69_agent import (Environment, teacher, fit, trajectory, DIMS, BUDGETED,
                        first, swapped, final, soft, logits)
from mq69_replay import policy
from mq69_score import evidence


def bank(n=84):
    r = np.random.default_rng(15)
    return dict(h=r.choice([-1, 1], n), screen=r.normal(size=(n, 2)), direct=r.normal(size=(n, 2)),
                j=r.integers(0, 2, n), single=np.zeros(n))


class Agent(unittest.TestCase):
    def setUp(self):
        self.b = bank()
        self.src = dict(self.b, y=np.sign(self.b["direct"][:, 0]), ref=self.b["h"])
        self.w = np.random.default_rng(200).normal(size=sum(DIMS))

    def test_budget_and_nesting(self):
        for arm in BUDGETED:
            _, paid, take = policy(self.b, "hash", arm, self.w)
            self.assertEqual(int(paid.sum()+paid[:, 2].sum()), 84+42+2*10)
            self.assertFalse(np.any(paid[:, 2] & ~paid[:, 1]))
            self.assertFalse(np.any(take & ~paid[:, 2]))

    def test_hidden_reads(self):
        y, calls, take = policy(self.b, "hash", "O", self.w)
        never = np.where(~calls[:, 1])[0]
        self.b["screen"][never, 1-self.b["j"][never]] = np.nan
        self.b["direct"][~calls[:, 2]] = np.nan
        for a, b in zip(policy(self.b, "hash", "O", self.w), (y, calls, take)):
            np.testing.assert_array_equal(a, b)

    def test_only_use_selected_raw(self):
        y, calls, take = policy(self.b, "hash", "O", self.w)
        self.b["direct"] *= -1
        z, c, _ = policy(self.b, "hash", "O", self.w)
        np.testing.assert_array_equal(c, calls)
        np.testing.assert_array_equal(y[~calls[:, 2]], z[~calls[:, 2]])

    def test_duplicate_and_illegal_observations(self):
        e = Environment(*(self.b[k] for k in ("screen", "direct", "h", "j")))
        for phase, rows in ((0, [1, 1]), (1, [1]), (0, [-1]), (0, [84]), (3, [0])):
            with self.assertRaises(ValueError):
                e.call(phase, np.array(rows))
        e.call(0, np.array([1]))
        with self.assertRaises(ValueError):
            e.call(0, np.array([1]))

    def test_forbid_labels(self):
        for key in ("ref", "y"):
            with self.assertRaises(ValueError):
                policy(dict(self.b, **{key: self.src[key]}), "red", "O", self.w)

    def test_full_palette(self):
        for mode in ("hash", "red", "blue"):
            out = policy(self.b, mode, "F", self.w)[0]
            np.testing.assert_array_equal(out, np.sign(self.b["screen"].sum(1))*self.b["h"])

    def test_fallback(self):
        self.b["h"][:3] = 0
        self.b["single"][:2] = [-1, 1]
        self.b["screen"][:3] = np.nan
        y, paid, take = policy(self.b, "hash", "O", self.w)
        np.testing.assert_array_equal(y[:3], [-1, 1, np.sign(self.b["direct"][2].sum())])
        self.assertEqual(paid[:3].sum(), 1)
        self.assertTrue(take[2])

    def test_anchoring(self):
        u = np.array([1., 1.])
        x = u, u, u, np.ones((2, 2)), np.array([1, -1]), u
        self.assertEqual(teacher(*x, False)[2].tolist(), [0, 0])
        self.assertEqual(teacher(*x, True)[2].tolist(), [0, 4])

    def test_cancellation(self):
        e = evidence(np.array([1., -1., 1., 1.]), np.ones(4), np.array([1, -1, -1, 1]),
                     np.ones(4), np.array([False, False, False, True]))
        self.assertEqual([e[k] for k in ("both", "identity_wrong", "cancelled", "absent")], [1]*4)

    def test_occupancy(self):
        p, trace = fit(self.src, "O", 7, steps=6)
        q, same = fit(self.src, "O", 7, steps=6)
        np.testing.assert_array_equal(p, q)
        self.assertFalse(np.array_equal(trace[1][0], trace[1][2]))
        _, fixed = fit(self.src, "K", 7, steps=6)
        np.testing.assert_array_equal(fixed[1][0], fixed[1][2])
        for a, b in zip(trace, same):
            np.testing.assert_array_equal(a, b)

    def test_policy_changes_visited_states(self):
        v = [np.zeros(d) for d in DIMS]
        v[0][0] = 1e4
        ix = []
        for s in (1, -1):
            _, _, visits = trajectory([s*x for x in v], self.src, self.src["j"], "O",
                                      np.random.default_rng(123))
            ix.append(visits[0])
        self.assertLess(len(set(ix[0]) & set(ix[1])), 3)

    def test_gradients_conditional_on_visited_states(self):
        j = self.src["j"]
        w = np.split(self.w, np.cumsum(DIMS)[:-1])
        g, _, (a, b, _, conflict) = trajectory(w, self.src, j, "O", np.random.default_rng(4))
        u, v = (self.b["screen"][np.arange(len(j)), k] for k in (j, 1-j))
        raw, h = self.b["direct"], self.b["h"]
        ta, tb, tc = teacher(u, v, h, raw, h, self.src["y"], True)
        def loss(x):
            l1 = -soft(ta) @ np.log(soft(first(u, j) @ x[0]))
            l2 = -soft(tb[a]) @ np.log(soft(swapped(u[a], v[a]) @ x[1]))
            r = logits(final((u[b]+v[b])/2, raw[b]) @ x[2])
            p = logits(tc[b])
            l3 = -(p*np.log(r)+(1-p)*np.log1p(-r))
            return l1+l2+l3[conflict].sum()/max(1, sum(conflict))
        for i, vec in enumerate(w):
            for k in range(len(vec)):
                old = vec[k]
                vec[k] = old+1e-5
                plus = loss(w)
                vec[k] = old-1e-5
                minus = loss(w)
                vec[k] = old
                self.assertAlmostEqual(g[i][k], (plus-minus)/2e-5, places=7)
