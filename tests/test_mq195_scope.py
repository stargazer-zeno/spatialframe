"""Exercise change bounds, missing tools, anatomical conflicts and original row restoration."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq195_views import switches, votes, bounds, same
from mq181_check import restore


class Scope(unittest.TestCase):
    def test_changes_cancel_or_appear(self):
        x = np.ones((13,4,6))
        x[0,0,1] = -1
        x[:,1,1] = -1
        x[0,2,:2] = [-2,-20]
        k = switches(x,np.ones(4,bool))
        same(k["fold_vs_mean"],[[1,1],[1,1]])
        self.assertEqual(k["fold_sign_changes"],14)

    def test_missing_skipped(self):
        k = switches(np.ones((13,1,6)),np.array([False]))
        self.assertEqual(k["invalid"],1)
        self.assertIsNone(k["median_mm"])

    def test_indices_and_fallback(self):
        base = np.array([[1,0,-1],[-1,1,0],[0,1,-1]])
        act = np.array([[1,0],[0,-1]])
        z = restore(base,np.array([2,0]),act)
        same(z[1,0],base[1])
        same(z[0,0],base[0])
        same(z[2,0],[1,1,1])
        same(z[0,1],-1)
        same(z[2,1],base[2])

    def test_duplicate_indices(self):
        with self.assertRaises(ValueError):
            restore(np.zeros((3,3)),np.array([0,0]),np.ones((2,2)))

    def test_count_movement(self):
        tools = np.ones((4,7),int)
        tools[:2,1] = -1
        tools[0,-1] = -1
        tools[3,0] = 0
        ans = np.ones((4,8,3),int)
        ans[:2,1] = -1
        r = bounds(tools,ans,np.array([1,1,2,3]))
        same([r[k] for k in ("common","disagree","toward_body","away_from_body")],[3,1,1,1])
        same(r["bounds"]["G-C"]["groups"],[1]*3)
        same(r["bounds"]["G-C"]["max_pp"],[50.]*3)

    def test_fallback_changes_depend_on_model(self):
        a = np.ones((1,8,3),int)
        a[0,0,1] = 0
        r = bounds(np.ones((1,7),int),a,np.array([0]))
        same(r["bounds"]["G-C"]["changed"],[0,1,0])
