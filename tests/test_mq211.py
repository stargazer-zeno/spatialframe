"""Synthetic MQ211 tests for obligatory changes, ties and paired scores."""
import unittest
import numpy as np
from mq211_stats import switches,compare


class Evaluation(unittest.TestCase):
    def test_reverse(self):
        a = np.ones(5,int)
        z = switches(np.array([1,-1,1,-1,0]),np.array([-1,1,1,-1,-1]),a,-a)["reverse"]
        self.assertEqual(z["n"],5)
        self.assertEqual(z["changed"],2)
        for k in ("right","wrong","only_ankle","only_knee","missing"):
            self.assertEqual(z[k],1)

    def test_same(self):
        a = np.ones(4,int)
        z = switches(a,np.array([1,1,-1,0]),a,a)["same"]
        self.assertEqual([z["right"],z["changed"],z["missing"]],[2,1,1])

    def test_boundary(self):
        a = np.ones(5,int)
        z = switches(a,a,a,np.zeros(5,int))
        self.assertEqual(z["tie"]["n"],5)
        self.assertEqual(z["tie"]["knee_right"],0)
        self.assertEqual(z["reverse"]["n"],0)

    def setUp(self):
        self.z = np.ones((6,273,2,2),int)
        self.a = np.ones((273,2,2),int)
        self.b = self.a.copy()
        self.b[0,0,0] = -1
        self.z[0,0,0,0] = -1
        self.batch = np.tile([65]*5+[130]*10+[78]*6,13)

    def test_both_parts(self):
        self.z[1,2,0,1] = -1
        r = compare(self.z,self.b,self.a,self.batch)
        self.assertEqual(r["methods"]["transfer"]["all_four"],273)
        self.assertEqual(r["methods"]["transfer"]["eight"],272)
        self.assertEqual(r["methods"]["copy"]["eight"],271)
        self.assertEqual(r["changes"]["copy"]["gain"],2)
        self.assertEqual(r["tests"]["copy"]["uncertainty"]["p"],1)

    def test_missing_stays_in_denominator(self):
        self.z[0,5] = 0
        r = compare(self.z,self.b,self.a,self.batch)
        self.assertEqual(r["methods"]["transfer"]["all_four"],272)
        self.assertEqual(r["changes"]["copy"]["net"],0)
        self.assertEqual(r["changes"]["copy"]["loss"],1)
        self.assertEqual(r["methods"]["transfer"]["missing"],4)

    def test_subjects(self):
        self.z[0,42,0,0] = -1
        r = compare(self.z,self.b,self.a,self.batch)
        self.assertEqual(r["tests"]["copy"]["per_subject"][:3],[1,0,-1])
        self.assertEqual(r["tests"]["copy"]["people"],[1,11,1])
