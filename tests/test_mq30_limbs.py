"""Synthetic tests for the MQ30 training firewall, transfer and statistics.

Usage: python -B -m unittest discover -s tests -p 'test_mq30*.py' -v.
No real images, labels or models are accessed.
"""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq30_data import components, decode, labels, tags
from mq30_fit import targets, nested, calibrate, transfer, FUSIONS
from mq30_stats import match, rank, contrast, balanced, balanced_ci, tail, null_stats


class Guard(unittest.TestCase):
    def test_decode_bypasses_non_source_body(self):
        permitted = json.dumps(dict(id="abc", n=2, family="human2", answer="A")).encode()
        self.assertEqual(decode([b'{"id":"d","answer":BROKEN', permitted], {"abc"}), {"abc": -1})

    def test_missing_and_repeated(self):
        row = b'{"id":"e", "answer":"B", "family":"human2", "n":2}'
        with self.assertRaises(ValueError):
            decode([row, row], {"e"})
        with self.assertRaises(ValueError):
            decode([row], {"b"})

    def test_no_mixed_supervision(self):
        with self.assertRaisesRegex(ValueError, "mixed training"):
            labels([], ("hand", "foot"))

    def test_components_transitive(self):
        rows = [dict(question=q, sha=s) for q, s in zip("aabccz", "xyzww9")]
        idx = [dict(group=g) for g in "abbdef"]
        c = components(rows, idx)
        self.assertEqual(c[0], c[2])
        self.assertEqual(c[3], c[4])
        self.assertEqual(len(set(c)), 3)

    def test_multi_cue(self):
        t = tags("Which leg of the leftmost skater is bent behind him with the toes raised?")
        self.assertEqual(t, {"toes_heel", "shape", "person_position", "depth_motion", "lift"})
        self.assertNotIn("ankle", tags("Which foot is on the ground?"))


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(92)
        self.x = rng.normal(size=(40, 2, 5))
        self.text = rng.normal(size=(40, 5))
        self.q = np.array([str(i//2) for i in range(40)])
        self.folds = np.arange(40)//2 % 4
        self.hand = np.arange(40) < 24
        self.y = np.where(self.hand, rng.choice([-1, 1], 40), 0)
        self.loc = np.arange(20)
        self.a, self.u = rng.normal(size=(2, 20, 2))
        self.h = rng.choice([-1, 1], 20)
        self.h[-4:] = 0

    def fit(self):
        return nested(self.x, self.text, self.q, self.folds, self.hand, self.y,
                      (self.loc, self.a, self.u, self.h), draws=9)

    def test_nonzero_target_rejected(self):
        self.y[-1] = -1
        with self.assertRaisesRegex(ValueError, "firewall"):
            self.fit()

    def test_no_target_marker(self):
        self.loc[-1] = 27
        with self.assertRaisesRegex(ValueError, "source"):
            self.fit()

    def test_outer_labels_cannot_leak(self):
        d, pars = self.fit()
        for k in range(4):
            held = self.folds == k
            self.y[held] *= -1
            alt, weights = self.fit()
            self.y[held] *= -1
            for name in pars:
                if name.startswith(f"fold{k}_"):
                    np.testing.assert_array_equal(weights[name], pars[name])
            for key in ("H", "P", "residual", "text", "null", "majority"):
                np.testing.assert_array_equal(alt[key][held], d[key][held])
            for key in FUSIONS:
                np.testing.assert_array_equal(alt[key][held[self.loc]], d[key][held[self.loc]])

    def test_lower_features_cannot_change_model(self):
        d, pars = self.fit()
        self.x[~self.hand] *= 40
        self.text[~self.hand] -= 12
        alt, weights = self.fit()
        for name in pars:
            np.testing.assert_array_equal(weights[name], pars[name])
        self.assertFalse(np.array_equal(d["H"], alt["H"]))

    def test_centering_and_permutations(self):
        y = np.array([1, 1, -1, -1, 1])
        Y, changed = targets(y, np.array(list("aaabb")), 0, 37)
        np.testing.assert_allclose(Y[:, 1], [1/3, 1/3, 1/3, 0, 0])
        np.testing.assert_allclose(Y[:, 1]+Y[:, 2], y)
        self.assertTrue((Y[:3, -37:].sum(0) == 1).all())
        self.assertTrue((Y[:, 3:].sum(0) == y.sum()).all())
        np.testing.assert_array_equal(changed[1], (Y[:, -37:] != y[:, None]).sum(0))

    def test_singletons(self):
        y = np.array([1, -1, 1, -1])
        Y, counts = targets(y, np.array(list("abcd")), 2, 10)
        self.assertTrue((counts[1] == 0).all())
        self.assertTrue((Y[:, 2] == 0).all())

    def test_missing_fallback(self):
        s = self.x[:20, :, 0]
        ok = self.h != 0
        fit = calibrate(s[ok], self.a[ok], self.u[ok], self.h[ok], self.y[:20][ok])
        self.a[~ok] = np.nan
        self.u[~ok] = np.nan
        scores = transfer(s, self.a, self.u, self.h, fit)
        for name in FUSIONS:
            self.assertTrue((scores[name][~ok] == np.sign(s[~ok].mean(1))[:, None]).all())
        self.u[0, 0] = np.nan
        with self.assertRaises(ValueError):
            transfer(s, self.a, self.u, self.h, fit)

    def test_hidden_order(self):
        s = self.x[:16, :, 0]
        views = [s, self.a[:16], self.u[:16]]
        pars = calibrate(*views, self.h[:16], self.y[:16])
        before = transfer(*views, self.h[:16], pars)
        for v in views:
            v[:, 1] *= -100
        after = transfer(*views, self.h[:16], pars)
        for name in ("M", "fixed", "SA"):
            np.testing.assert_array_equal(before[name][:, 0], after[name][:, 0])


class Counts(unittest.TestCase):
    def test_duplicate_exclusion(self):
        fixed, all_pairs = match(["a"]*4, [-1, 1, -1, 1], [1, 1, 2, 3])
        self.assertEqual(fixed.tolist(), [[2, 3]])
        self.assertEqual(len(all_pairs[0]), 3)

    def test_pair_order_and_abstention(self):
        y = np.array([-1, 1, -1, 1, -1, 1])
        z = np.array([[-1, -1], [2, 2], [1, 1], [2, 2], [0, 0], [0, 0]])
        fixed, groups = match(list("aabbcc"), y, list(range(6)))
        m = z.mean(1)
        self.assertEqual(rank(m, fixed).tolist(), [1., 1., .5])
        r = contrast(m, z, y, fixed, groups, np.ones((8, 3)))
        self.assertEqual((r["both"], r["four"], r["wins"], r["ties"]), (1, 1, 2, 1))
        self.assertEqual(r["sign_tail"], .25)

    def test_exact_tail(self):
        self.assertIsNone(tail(0, 0))
        self.assertEqual(tail(1, 2), .875)

    def test_balanced_cluster_bounds(self):
        y = np.array([-1, 1, 1])
        hit = np.array([True, False, False])
        self.assertEqual(balanced(hit, y), .5)
        w = np.array([[1., 1, 1], [1, 0, 0], [0, 1, 1]])
        self.assertEqual(balanced_ci(hit, y, w), [50., 50.])

    def test_shuffle_tie_accounting(self):
        m = np.array([-1, 2])
        a = null_stats(np.column_stack([m, -m, m]), m, np.sign(m), np.array([[0, 1]]))
        self.assertEqual(a["rank"]["ge"], 2)
        self.assertEqual(a["balanced"]["ge"], 2)
