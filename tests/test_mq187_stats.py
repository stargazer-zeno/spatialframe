"""Exercise MQ187 doubled errors, common support and clip exclusions with unittest."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq187_stats import coupled, splits, same


class Errors(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[1,-1]]*4)
        self.z = np.ones((4,2,2,4),dtype=int)
        self.z[:,:,:,:2] = np.array([[1,-1],[-1,1],[1,1],[-1,-1]])[:,None,None]
        self.uv = np.zeros((4,8,2))
        self.uv[:,1::2,0] = 40

    def counts(self):
        a,b = self.z[:,:,0],self.z[:,:,1]
        return coupled(self.z,np.where(a==b,a,0),self.ref,self.uv)

    def test_both(self):
        s = self.counts()["main"]["total"]
        same([s[k] for k in ("correct","left_only","right_only","double")],[1,1,1,1])
        same(s["expected"],1)

    def test_collapsed(self):
        s = self.counts()["main"]["total"]
        self.assertEqual(s["rate"],.5)

    def test_half(self):
        d = self.counts()
        self.assertEqual(d["main"]["strata"]["left_overlap"]["views"],2)
        self.assertEqual(d["half"]["strata"]["left_overlap"]["views"],0)

    def test_empty(self):
        self.z[:,:,1] *= -1
        d = self.counts()
        self.assertIsNone(d["main"]["conditional_expected"])
        self.assertIsNone(d["half"]["total"]["rate"])

    def test_common(self):
        self.z[0,0,1,0] *= -1
        self.z[1,1,1,1] *= -1
        d = self.counts()
        self.assertEqual(d["common"],2)
        self.assertEqual(d["main"]["filtered_correct"],1)
        self.assertEqual(d["half"]["filtered_wrong"],1)
        self.assertEqual(d["main"]["common"]["double"],0)

    def test_missing(self):
        self.z[:,0,0,0] = 0
        s = self.counts()["main"]
        self.assertEqual(s["original_missing"],4)
        self.assertEqual(s["filtered_wrong"],0)
        self.assertEqual(s["total"]["stable"],0)

    def test_invalid(self):
        self.ref[0,0] = 0
        with self.assertRaises(ValueError):
            self.counts()

    def test_omit(self):
        p = np.repeat(self.ref[:,:,None],2,axis=2)
        p[1,0,0] *= -1
        p[2,1,1] *= -1
        d = splits(p,self.ref,p[:,:,0]!=0,dict(all=np.ones(4,bool)),np.arange(1,5))
        self.assertEqual(d["omit_one"]["2"]["all"]["net"],-1)
        self.assertEqual(d["omit_one"]["3"]["all"]["net"],1)
        self.assertEqual(d["per_clip"]["3"]["all"]["loss"][1],1)
