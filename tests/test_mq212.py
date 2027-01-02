"""Synthetic MQ212 tests for obligatory changes, ties and paired scores."""
import unittest
import numpy as np
from mq212_stats import switches,compare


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
        self.z = np.ones((10,273,2,4),int)
        self.y = np.ones((273,2,4),int)
        self.y[0,0,3] = -1
        self.z[0,0,0,3] = -1
        self.batch = np.tile([65]*5+[130]*10+[78]*6,13)

    def test_primary(self):
        self.z[0,20,1,0] = -1
        r = compare(self.z,self.y,self.batch)
        self.assertEqual(r["methods"]["geometry"]["KB"]["both"],273)
        self.assertEqual(r["methods"]["geometry"]["both_body"],272)
        self.assertEqual(r["methods"]["geometry"]["eight"],272)
        self.assertEqual(r["changes"]["direct"]["gain"],1)
        self.assertEqual(r["changes"]["eight"]["net"],0)

    def test_missing(self):
        self.z[0,5] = 0
        r = compare(self.z,self.y,self.batch)
        self.assertEqual(r["methods"]["geometry"]["KB"]["both"],272)
        self.assertEqual(r["changes"]["direct"]["net"],0)
        self.assertEqual(r["changes"]["direct"]["loss"],1)
        self.assertEqual(r["methods"]["geometry"]["missing"],8)

    def test_subjects(self):
        self.z[0,42,0,3] = -1
        r = compare(self.z,self.y,self.batch)
        self.assertEqual(r["tests"]["direct"]["per_subject"][:3],[1,0,-1])
        self.assertEqual(r["tests"]["direct"]["people"],[1,11,1])
