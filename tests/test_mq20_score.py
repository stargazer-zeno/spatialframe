"""Test sign-preserving calibration and stopping rules on artificial arrays.

Usage: python -B -m unittest discover -s tests -p 'test_mq20_score.py' -v.
"""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq20_score import decision, invariants, distribution, error_diff, Cluster
from mq20_fit import METHODS


class AssessTests(unittest.TestCase):
    def test_common_offset_rescues_without_reordering(self):
        x = np.array([[1.,1.2],[2.,2.3]])
        pair = np.array([[0,1]])
        y = invariants(x,np.array([1.5,1.5]),np.zeros(2,int),pair)
        self.assertTrue((y[0]<0).all() and (y[1]>0).all())
        with self.assertRaises(ValueError):
            invariants(x,np.array([1.5,1.6]),np.zeros(2,int),pair)

    def test_error_reduction_direction(self):
        result = error_diff(Cluster(np.array(["a","a","b"])),np.ones(3),np.zeros(3))
        self.assertEqual(result, dict(ci=[1.,1.],reduction=1.))
        self.assertEqual(distribution(np.ones(90))["median"],1.)

    def test_equal_performance_and_permutation_do_not_pass(self):
        stats = {name: dict(mse=1.,groups={k:dict(four=8,dual=12)
                 for k in ["all","hand","limbs"]}) for name in METHODS}
        diff = {"base":{"four":dict(delta_pp=4.,ci_pp=[1,9])},
                "constant":{"error":{"ci":[0.2,2.]}}}
        reference = dict(mse={"p05":1.}, four={"p95":8.})
        self.assertFalse(decision(stats,diff,reference)["passes"])
        stats["question"]["mse"] = .5
        stats["question"]["groups"]["all"]["four"] = 10
        self.assertTrue(decision(stats,diff,reference)["passes"])
        stats["question"]["groups"]["hand"]["four"] = 7
        self.assertFalse(decision(stats,diff,reference)["passes"])
