"""Test the MQ20 training split, canonical prompts, calibration and shuffles.

Run python -B -m unittest discover -s tests -p 'test_mq20_fit.py' -v.
All inputs are synthetic.
"""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq20_fit import centers, estimate, keys_for, line, null_text, outer


class CalibrationTests(unittest.TestCase):
    def test_both_sides_equal_weight_and_no_singletons(self):
        values = np.array([1,1,4,-4,9,8,7])
        keys = np.array([0,0,0,0,4,5,5])
        y = np.array([1,1,1,-1,1,-1,-1])
        ids, c = centers(values,keys,y)
        np.testing.assert_array_equal(ids,[0])
        np.testing.assert_allclose(c,[-1])
        ids, raw = centers(values,keys)
        np.testing.assert_array_equal(ids,[0,4,5])
        np.testing.assert_allclose(raw,[.5,9,7.5])

    def test_options_are_part_of_the_key(self):
        questions = [dict(question="q",options=x) for x in [["a","b"],["b","a"],["a","b"]]]
        np.testing.assert_array_equal(keys_for(questions),[0,1,0])

    def test_positive_zero_and_negative_slope(self):
        x = np.array([[1,2,3],[-1,-2,-3],[1,1,1]])
        np.testing.assert_allclose(line(x,np.array([4,7,10])), [[1,3],[7,0],[7,0]])

    def test_null_blocks(self):
        z = np.arange(8,dtype=float)
        splits = np.repeat([1,2],4)
        parts = np.array(list('hhhehhee'))
        sim, count = null_text(z,splits,parts,0,90)
        self.assertEqual(count,7)
        np.testing.assert_array_equal(sim,null_text(z,splits,parts,0,90)[0])
        for ids in [[0,1,2],[3],[4,5],[6,7]]:
            np.testing.assert_array_equal(np.sort(sim[:,ids]),np.tile(z[ids],(90,1)))

    def setUp(self):
        self.x = tuple(np.random.default_rng(12).normal(size=(3,32,10)))
        self.k = np.arange(32)//2*2
        self.p = np.array(list("hheehhee")*4)
        self.f = np.arange(32)//8
        self.y = np.tile([-1,1],16)

    def run_fit(self, pool):
        return outer(self.x,self.y,self.k,self.p,self.f,1,pool,draws=20)

    def test_outer_labels_cannot_affect_head_or_offsets(self):
        pool, changed = {}, {}
        ids, a, info, q = self.run_fit(pool)
        self.y[ids] = 1
        _, b, new_info, new_q = self.run_fit(changed)
        self.assertEqual(set(pool),{(0,2),(0,3),(2,3),(0,2,3)})
        self.assertEqual(info,new_info)
        np.testing.assert_array_equal(q,new_q)
        for name in pool:
            np.testing.assert_array_equal(pool[name],changed[name])
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_foreign_picture_does_not_change_single_decision(self):
        ids, a, before, _ = self.run_fit({})
        self.x[0][ids[0]] += 100
        self.x[1][ids[0]] += 100
        _, b, after, _ = self.run_fit({})
        self.assertEqual(before,after)
        np.testing.assert_array_equal(a["question"],b["question"])
        np.testing.assert_array_equal(a["image"][1:],b["image"][1:])
        self.assertFalse(np.allclose(a["image"][0],b["image"][0]))
        np.testing.assert_array_equal(b["question"][0::2],b["question"][1::2])

    def test_reject_leaking_folds(self):
        with self.assertRaises(ValueError):
            estimate(self.y,self.y,self.y,self.k,self.p,self.f,1)
        self.k[10] = 0
        with self.assertRaises(ValueError):
            self.run_fit({})

    def test_no_changes_when_reusing_cache(self):
        groups = {}
        for k in (3,2,1,0):
            _, pred, _, _ = outer(self.x,self.y,self.k,self.p,self.f,k,groups,draws=10)
            _, fresh, _, _ = outer(self.x,self.y,self.k,self.p,self.f,k,{},draws=10)
            np.testing.assert_array_equal(pred["question"],fresh["question"])
        self.assertEqual(len(groups),10)
