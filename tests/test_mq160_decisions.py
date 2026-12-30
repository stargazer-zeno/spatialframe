"""MQ160 response, sign-only and matched-budget control tests."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq160_decisions import variants, summary, sign, assign, frozen, permuted


class Controls(unittest.TestCase):
    def test_no_information_if_both_carry_original_sign(self):
        s = np.array([2., -3., 1., 1., 1.])
        r = np.array([1., 1., 2., 1., -1.])
        v = variants(s, r)
        np.testing.assert_array_equal(v["plus_sign"], [2, -3, 1, 1, 0])
        np.testing.assert_array_equal(v["minus_sign"], [2, -3, -1, 0, 1])
        d = summary(s, r)
        self.assertEqual((d["raw_larger"], d["turn_larger"], d["equal"]), (2, 1, 2))
        self.assertAlmostEqual(d["plus_share"], (v["plus"]**2).sum()/((s@s+r@r)/2))
        np.testing.assert_array_equal(sign(np.array([-1.e-15, 1.e-15, .1])), [0, 0, 1])

    def test_half_shrinkage_and_affine_intercept(self):
        f = np.array([0, 1, 1, 0])
        offer = np.array([-1., 1., 1., -1.])
        c = np.ones((4, 3))
        banks = [dict(P=dict(intercept=b, weight=[0, 0, 0, w], mu=[1, 1, 1, 1],
                             scale=[1, 1, 1, 2])) for b, w in [(1., .4), (2., .8)]]
        s, r = np.array([1., 4., -2., 3.]), np.array([5., 4., 0., -2.])
        v = variants(s, r)
        def run(k):
            return frozen(banks, f, c, offer, "P", v[k])
        np.testing.assert_allclose((run("plus")+run("minus"))/2, run("half"))
        np.testing.assert_allclose(run("plus")-run("minus"), [.2, .4, .4, .2]*offer*r)

    def test_zero_never_overrides_and_common_pool(self):
        f = np.array([0, 0, 0, 1, 1])
        mask = np.ones(5, dtype=bool)
        ok = dict(a=mask, b=np.array([1, 0, 1, 1, 0], bool))
        val = dict(a=np.array([1., 9., -2., 3., 5.]), b=np.ones(5))
        natural, forced, p, q = assign(val, ok, mask, f, np.array([4, 0, 1, 3, 2]),
                                        np.array([1, 0, 0, 1, 1], bool))
        np.testing.assert_array_equal(natural["b"], ok["b"])
        np.testing.assert_array_equal(forced["a"], [1, 0, 0, 1, 0])
        np.testing.assert_array_equal(forced["b"], [0, 0, 1, 1, 0])
        np.testing.assert_allclose(p, [.5, 0, .5, 1, 0])
        self.assertEqual(q, [[1, 1, 2], [2, 1, 1], [0, 0, 0], [0, 0, 0]])

    def test_permutation_with_unmatched_items(self):
        s = np.array([1, 2, 3, 4, 5])
        np.testing.assert_array_equal(permuted(s, np.array([-1, 2, 1, 4, 3])), [1, 3, 2, 5, 4])
        for d in ([1, 0, -1, 3, 4], [1, 2, -1, -1, -1]):
            with self.assertRaises(ValueError):
                permuted(s, np.array(d))
