"""MQ160 scorer safeguards with a synthetic audience and no training answers."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq158_score import Interval
from mq160_score import counts, contrasts
from mq160_decisions import policies, MAIN, CONTROLS, summary


class DecisionStats(unittest.TestCase):
    def test_paired_signs_and_denominators(self):
        a = np.array([1, 0, 0, 1, 0], bool)
        b = np.array([0, 1, 1, 0, 0], bool)
        subset = np.array([1, 0, 0, 1, 1], bool)
        self.assertEqual(counts(a, b, subset),
                         {"n": 3, "correct": 2, "fixed": 2, "harmed": 0, "net": 2})
        d = contrasts(a, b, {"sub": subset}, {"sub": Interval(np.array([0, 0, 1]))})
        self.assertAlmostEqual(d["sub"]["delta_pp"], 200/3)
        self.assertEqual(d["sub"]["groups"], 2)

    def test_constant_signal_and_energy(self):
        x = np.array([1., -1, 1, -1])
        self.assertEqual(summary(x, x)["plus_share"], 1.)
        self.assertEqual(summary(x, -x)["plus_share"], 0.)
        d = summary(x, x*0)
        self.assertIsNone(d["corr"])
        self.assertEqual(d["nonzero"], 0)
        self.assertEqual(d["plus_share"], .5)

    def test_raw_gate_fixed_and_only_support_changes(self):
        n = 12
        f = np.arange(n) % 4
        c = np.ones((n, 3))
        offer = np.where(np.arange(n) % 2, 1, -1)
        pool = np.arange(n) < 8
        support = np.where(np.arange(n) % 3, 1., -1.)
        orig = {k: support.copy() for k in MAIN+CONTROLS}
        turned = {k: -2*support for k in orig}
        state = {k: dict(intercept=.125, mu=[0]*4, scale=[1]*4, weight=[0, 0, 0, 1])
                 for k in orig}
        state.update(confidence=dict(intercept=-1., mu=[0]*3, scale=[1]*3, weight=[0]*3))
        raw = (support*offer > 0) & pool
        val, _, act, forced, _, _ = policies(orig, turned, [state]*4, f, c, offer, pool,
                                              np.ones(n, bool), raw)
        np.testing.assert_array_equal(act["body_minus"], raw)
        np.testing.assert_array_equal(act["body_plus"], pool & ~raw)
        self.assertFalse(act["confidence"].any())
        np.testing.assert_allclose(val["body_plus"], val["native_mean"])
        self.assertEqual(len(set(x.sum() for x in forced.values())), 1)
