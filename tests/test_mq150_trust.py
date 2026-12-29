"""Run test_mq150_trust with unittest. Synthetic votes exercise credit and scoring."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq150_trust as policy
from mq150_run import compare, summarize

same = np.testing.assert_array_equal


def fixture():
    a = np.ones((8, 2), int)
    k = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]*2)
    scores = np.repeat(k[..., None], 2, axis=2)
    z = dict(A=a, X=k, D=k, active=np.ones(8, bool), raw=scores, marked=scores.copy(),
             pair=np.ones(8, bool), group=np.arange(8), fold=np.repeat([0, 1], 4))
    return z, np.array([1, -1, 1, -1, -1, 1, -1, 1])


class TrustTest(unittest.TestCase):
    def test_efficiency(self):
        rows = np.array(list(itertools.product((-1, 0, 1), repeat=4)))
        k, a = rows[:, :2], rows[:, 2:]
        for y in (-1, 1):
            def value(p):
                return (p == y).sum(1)+(p == y).any(1)
            credits = policy.credits(k, a, np.full(len(k), y), 1)
            same(credits.sum(1), value(a)-value(k))
            same(credits[k == a], 0)

    def test_last_correct(self):
        z, y = fixture()
        c = policy.credits(z["X"], z["A"], y, 1)
        same(c[:3], [[1.5, 1.5], [0, -2], [1, 0]])
        same(c[4], [-1.5, -1.5])

    def test_symmetry(self):
        z, y = fixture()
        k, a = z["X"], z["A"]
        same(policy.credits(k, a, y, 1)[:, ::-1], policy.credits(a[:, ::-1], k[:, ::-1], y, 1)*-1)
        reverse = {k: -v if k in ("A", "X", "D", "raw", "marked") else v for k, v in z.items()}
        same(policy.features(z), policy.features(reverse))

    def test_partner_not_used_at_inference(self):
        z, y = fixture()
        heads = policy.fit(z, y)
        ans = policy.apply(z, heads)
        for key in ("A", "X", "D", "raw", "marked"):
            z[key][:, 1] *= -1
        alt = policy.apply(z, heads)
        for key in "GIB":
            same(ans[key][:, 0], alt[key][:, 0])

    def test_preserve_ties_and_unavailable(self):
        z, y = fixture()
        model = policy.fit(z, y)
        z["active"][0] = False
        z["X"][1] = 0
        z["marked"][2, 0] = [-2, 1]
        ans = policy.apply(z, model)
        for key in "CKGIB":
            same(ans[key][:2], z["A"][:2])
        self.assertEqual(ans["C"][2, 0], 1)

    def test_holdout_labels_cannot_change_fold(self):
        z, y = fixture()
        first, _ = policy.cross_fit(z, y)
        y[:4] *= -1
        second, _ = policy.cross_fit(z, y)
        for key in "GIB":
            same(first[key][:4], second[key][:4])

    def test_group_leak(self):
        z, y = fixture()
        z["group"][4] = z["group"][0]
        with self.assertRaisesRegex(ValueError, 'cross-fold group'):
            policy.cross_fit(z, y)

    def test_joint_box_failure(self):
        z, y = fixture()
        ans = policy.apply(z, policy.fit(z, y))
        obj = np.zeros(8, bool)
        out = summarize(dict(ans, active=z["active"], group=z["group"]), y, obj)
        for v in out["policies"]["joint"].values():
            same(v["correct"], [0, 0])
            self.assertEqual(v["both_wrong"], 8)

    def test_cluster_sign(self):
        old = np.array([[True, False], [True, True], [False, False]])
        new = np.array([[False, False], [True, False], [False, False]])
        delta = compare(new, old, ["a", "a", "a"])
        same(delta["both_wrong_pp"], [33.3333]*3)
        same(delta["mean_pp"], [-33.3333]*3)
        self.assertEqual(delta["lost"], 1)
