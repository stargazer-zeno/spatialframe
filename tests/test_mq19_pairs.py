"""Synthetic checks for MQ19 pair diagnoses, matching and matched training objectives.

From the project root run python -B -m unittest discover -s tests -p 'test_mq19*.py' -v.
No model weights or experimental artifacts required.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq16_order import train_views
from mq19_pairs import combinations, coverage, metrics, sensitivity
from mq19_fit import ARMS, fit, learn, match, transform


class PairTests(unittest.TestCase):
    def test_distinct_errors_and_ties(self):
        x = np.array([[-1,-2], [2,3], [1,2], [3,4], [-3,1], [-2,2],
                      [-1,3], [2,-3], [0,1], [0,-1]], float)
        m = metrics(x, np.arange(10).reshape(-1, 2))
        self.assertEqual((m["four"], m["threshold"], m["joint_only"]), (1, 2, 1))
        self.assertEqual((m["one_order"], m["neither"], m["tied"], m["sign_tie"]), (1, 1, 1, 1))
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            metrics(x, np.array([[0, 1]]))

    def test_coverage_does_not_require_both_endpoints(self):
        r = coverage(np.arange(6).reshape(-1, 2), np.array([4,3,1,0]),
                     np.array([False,True,True,True]), 7)
        self.assertEqual(r, dict(images=3, two=1, one=1, none=1))

    def test_prompt_weighted_sensitivity(self):
        rows = [dict(question=q,options=["L","R"]) for q in 'aaabb']
        y = np.array([-1,1,1,-1,1])
        groups = combinations(rows, y, np.ones(5, bool))
        m = sensitivity(np.array([[-1,1,1,1,1]] * 2).T, groups)
        self.assertEqual(m["combinations"], 3)
        self.assertEqual(m["macro"]["four"], .5)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(300)
        self.a, self.b = rng.normal(size=(2, 14, 9))
        self.x = (self.a + self.b) / 2
        self.d = (self.a - self.b) / 2
        self.y = np.array([-1,1]*7)
        self.rows = [dict(question=q, options=["L","R"]) for q in "aaaaaabbccddxy"]
        self.parts = np.array(["hand"]*10 + ["eye"]*4)
        self.ix, self.alt, self.retained = match(self.rows,self.parts,self.y)

    def test_matched_control(self):
        self.assertEqual((len(self.ix), self.retained), (6, 2))
        np.testing.assert_array_equal(np.sort(self.ix, axis=0), np.sort(self.alt, axis=0))
        np.testing.assert_array_equal(self.parts[self.alt[:,0]], self.parts[self.alt[:,1]])

    def test_weight_and_inverse(self):
        eye = np.eye(len(self.y))
        for name in ARMS:
            m = transform(eye, self.ix, name)
            self.assertAlmostEqual(np.trace(m), len(self.y))
            np.testing.assert_allclose(transform(m, self.ix, name, True), eye, atol=1e-12)
        np.testing.assert_allclose(transform(eye,self.ix,"center") + transform(eye,self.ix,"gap"),
                                   2*transform(eye,self.ix,"weight"))

    def test_independent_augmented_least_squares(self):
        heads, _ = fit(self.a, self.b, self.y, (self.ix, self.alt))
        w, b = train_views(self.a, self.b, self.y)
        np.testing.assert_allclose(heads["dual"], np.r_[w,b], atol=1e-10)
        n, width = self.x.shape
        x = np.column_stack([self.x, np.ones(n)])
        d = np.column_stack([self.d, np.zeros(n)])
        s = np.linalg.norm(self.x-self.x.mean(0))/np.sqrt(n)
        for name in ARMS:
            ix = self.alt if name == "shuffle" else self.ix
            k = 0 if name == "dual" else len(ix)
            extra = []
            if name == "weight":
                extra = [np.eye(n)[j] / np.sqrt(2) for j in ix.ravel()]
            elif k:
                sign = -1 if name == "gap" else 1
                extra = [(np.eye(n)[i]+sign*np.eye(n)[j])/np.sqrt(2) for i,j in ix]
            t = np.vstack([np.eye(n), *extra]) * np.sqrt(n/(n+k))
            design = np.vstack([t@x, d, s*np.eye(width, width+1)])
            target = np.r_[t@self.y, np.zeros(n+width)]
            ref = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(heads[name], ref, atol=1e-10)

    def test_heldout_changes_do_not_change_any_fit(self):
        use = np.arange(len(self.y)) < 10
        def run():
            return learn(self.a,self.b,self.y,self.rows,self.parts,use)[0]
        orig = run()
        self.y[~use] *= -1
        self.a[~use] = np.nan
        self.b[~use] = 10000
        self.rows[-1]['question'] = 'a'
        for name, w in run().items():
            np.testing.assert_array_equal(w, orig[name])

    def test_no_pairs_reduces_to_baseline(self):
        ix = np.empty((0,2), int)
        heads, _ = fit(self.a,self.b,self.y,(ix,ix))
        for w in heads.values():
            np.testing.assert_array_equal(w, heads["dual"])
