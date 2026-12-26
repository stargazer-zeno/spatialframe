"""Synthetic tests for two-input MirrorQA calibration and donor inference.

Usage: python -B -m unittest discover -s tests -p 'test_mq29*.py' -v.
No archive or real answers are accessed.
"""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq29_fit import nested
from mq29_heads import train, evaluate, correct, design, disrupt, CELLS, ARMS
from mq29_score import validate, criteria, costs, BASES
from mq29_stats import arm, block, paired


class Evidence(unittest.TestCase):
    def test_frame_interaction(self):
        u = np.array([-1., 1., -1., 1.])
        h = np.array([-1., -1., 1., 1.])
        s = np.zeros((4, 2))
        v = np.column_stack([u, u])
        pars = train(s, s, v, h, u*h)
        out = evaluate(s, s, v, h, pars)
        self.assertTrue((out["M"] == (h*u)[:, None]).all())
        self.assertTrue((out["interaction"] == (h*u)[:, None]).all())
        self.assertTrue((out["add"] == 0).all())

    def test_shift_removal_before_sign(self):
        s = np.array([1., -1., 2., -2.])
        u = np.array([3., -4., -7., 8.])
        h = np.array([-1, 1, -1, 1])
        for i, j in CELLS:
            z = correct(s+(-1)**i*1.5, u+(-1)**j*3, h, i, j, [1.5, 3])
            np.testing.assert_array_equal(z, np.column_stack([s, u*h]))

    def test_design_fields(self):
        s, a, u, h = np.array([[2.], [4.], [7.], [-1.]])
        z = design(s, a, u, h)
        self.assertEqual(z["M"].tolist(), [[2., -7.]])
        self.assertEqual(z["SA"].tolist(), [[2., 4.]])
        self.assertEqual(z["add"].tolist(), [[2., 7., -1.]])
        self.assertEqual(z["interaction"].tolist(), [[2., 7., -1., -7.]])

    def test_invalid_order(self):
        x = np.ones((3, 2))
        with self.assertRaises(ValueError):
            train(x, x, x, np.array([0, 1, 1]), np.ones(3))

    def test_costs(self):
        c = costs()
        self.assertEqual(c["M"], dict(low=296, high=184, total=480))
        self.assertEqual(c["SA"], c["M"])
        self.assertEqual(c["B"]["high"], 368)
        self.assertEqual(c["s"]["total"], 296)
        self.assertEqual(c["anchor"]["total"], 848)


class Intervention(unittest.TestCase):
    def test_interventions(self):
        s = np.zeros((3, 2))
        u = np.array([[-5, -3], [3, 5], [-6, -4]])
        h = np.array([-1, 1, 1])
        pars = np.tile([0., 1., 0.], (4, 1))
        v = disrupt(s, u, h, pars, "identity")
        np.testing.assert_array_equal(v[:, :, 0], np.outer(np.sign(u[:, 0]), h))
        np.testing.assert_array_equal(v, disrupt(s, u, h, pars, "B_identity"))
        with self.assertRaises(ValueError):
            disrupt(s, u, h, pars, "action")
        w = disrupt(s, u, -np.ones(3), pars, "action")
        np.testing.assert_array_equal(w[:, :, 1], np.tile([1, -1, 1], (3, 1)))

    def test_fractional_hits_not_voting(self):
        v = np.array([[1, 1, -1, -1], [-1, -1, -1, 1]])
        y = np.ones(2)
        r = arm(v, y, np.ones(2), np.arange(2))
        self.assertEqual((r["correct"], r["all"], r["none"]), (.75, 0, 0))
        self.assertEqual(r["correct_by_cell"], [1, 1, 0, 1])

    def test_weights_against_donor_loop(self):
        rng = np.random.default_rng(42)
        n = 6
        w = np.array([[1]*n, [0, 1, 1, 3, 3, 1], [0, 1, 0, 0, 0, 2]])
        alt = rng.normal(size=(n, n, 4)) > 0
        own = alt[np.arange(n), np.arange(n)]
        a, b, dr, cells = block(own, alt, w)
        expected = []
        for weights in w:
            pop = np.repeat(np.arange(n), weights)
            expected.append(sum(own[i].mean()-alt[i, pop[pop != i]].mean() for i in pop))
        np.testing.assert_allclose(dr, expected, atol=1e-13)
        self.assertAlmostEqual((a-b).sum(), expected[0])
        np.testing.assert_allclose(a-b, cells.mean(1), atol=1e-13)

    def test_orphans(self):
        alt = np.ones((2, 2, 4), bool)
        weights = np.array([[3, 0], [0, 0], [1, 1]])
        _, _, values, _ = block(alt[:, 0], alt, weights)
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(values[1:].tolist(), [0., 0.])

    def test_require_self_consistency(self):
        alt = np.zeros((2, 2, 4), bool)
        with self.assertRaisesRegex(ValueError, "self control"):
            block(np.ones((2, 4), bool), alt, np.ones((1, 2)))

    def test_gain_and_loss_within_row(self):
        a = np.array([[1, 0, 0, 0]], bool)
        b = ~a
        r = paired(a, b, np.ones((4, 1)), np.ones(1), np.zeros(1))
        self.assertEqual((r["gains"], r["losses"], r["delta_pp"]), (.25, .75, -50.))

    def test_stop_rules(self):
        ok = dict(valid=20, ci_pp=[1., 3.], net_by_cell=[1, 2, 1, 1])
        p = {"M_vs_"+k: ok for k in BASES}
        p.update({k: ok for k in ("M_vs_fixed", "interaction_vs_add", "centered_vs_pooled",
                                  "centered_vs_M")})
        c = dict(identity=ok, action=ok)
        self.assertTrue(criteria(p, c)["upgrade"])
        p["M_vs_BBh"] = dict(ok, ci_pp=[0, 2])
        self.assertFalse(criteria(p, c)["upgrade"])
        p["M_vs_BBh"] = ok
        p["M_vs_SA"] = dict(ok, net_by_cell=[-1, 2, 1, 2])
        self.assertFalse(criteria(p, c)["budget"])
        self.assertFalse(criteria(p, dict(c, action=dict(valid=0, ci_pp=None)))["correspondence"])


class Isolation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261226)
        self.x = rng.normal(size=(56, 2, 8))
        self.f = np.arange(56) % 4
        self.y = rng.choice([-1, 1], 56)
        self.ix = np.arange(8, 48)
        self.h = rng.choice([-1, 1], 40)
        self.h[-8:] = 0
        self.a = rng.normal(size=(40, 2))
        self.u = rng.normal(size=(40, 2))
        self.u[-8:] = 0

    def run_model(self):
        return nested(self.x, self.y, self.f, self.ix, self.a, self.u, self.h)

    def test_outer_gold_invariance(self):
        d, p = self.run_model()
        for k in range(4):
            sel = self.f == k
            self.y[sel] *= -1
            new, params = self.run_model()
            self.y[sel] *= -1
            for name in d:
                np.testing.assert_array_equal(d[name][sel[self.ix]], new[name][sel[self.ix]])
            for key in p:
                if key.startswith(f"fold{k}_"):
                    np.testing.assert_array_equal(p[key], params[key])

    def test_no_hidden_assignment_access(self):
        d, _ = self.run_model()
        sel = (self.f[self.ix] == 0) & (self.h != 0)
        self.x[self.ix[sel], 1] += 100.
        self.a[sel, 1] -= 100.
        self.u[sel, 1] *= -50
        new, _ = self.run_model()
        for key in ("M", "centered", "pooled", "interaction", "SA", "add", "fixed"):
            np.testing.assert_array_equal(new[key][sel, 0], d[key][sel, 0])

    def test_fallback_and_tampering(self):
        d, p = self.run_model()
        reference = self.ix, self.a, self.u, self.h, d["S_raw"], d["anchor"][:, 0]
        validate(d, p, self.f, reference)
        for name in ARMS:
            np.testing.assert_array_equal(d[name][-8:], d["S"][-8:])
        d["M"][0, 0] *= -1
        with self.assertRaisesRegex(ValueError, "replay"):
            validate(d, p, self.f, reference)

    def test_duplicate_source(self):
        self.ix[1] = self.ix[0]
        with self.assertRaises(ValueError):
            self.run_model()
