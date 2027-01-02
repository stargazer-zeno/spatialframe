"""Exercise original-numbering and tie behavior for MQ203 with synthetic people."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq203_select import select,gather


class Selection(unittest.TestCase):
    def setUp(self):
        self.b = [[0,0,100,100],[0,0,40,45],[45,45,55,55],[60,60,95,95]]
        self.l = np.array([[5.,4.,8.],[6.,1.,7.],[5.,3.,6.]])

    def test_full(self):
        ids,_ = select(self.b,self.l,np.ones(3,bool))
        self.assertEqual(ids,[1,2,2,1,2,2])

    def test_hole(self):
        ids,_ = select(self.b,self.l,np.array([True,False,True]))
        self.assertEqual(ids[:3],[1,2,2])
        self.assertEqual(ids[3:],[1,3,3])

    def test_one(self):
        ids,_ = select(self.b,self.l,np.array([False,False,True]))
        self.assertEqual(ids[3:],[3,3,3])

    def test_empty(self):
        ids,why = select(self.b,self.l,np.zeros(3,bool))
        self.assertEqual(ids[3:],[0]*3)
        self.assertEqual(why[3:],["empty"]*3)

    def test_subset_fallback(self):
        self.l[2,0] = 8
        ids,why = select(self.b,self.l,np.array([False,True,True]))
        self.assertEqual((ids[1],ids[4],why[4]),(1,3,"tie"))

    def test_tie_resolved(self):
        self.l[2,0] = 8
        ids,why = select(self.b,self.l,np.array([True,True,False]))
        self.assertEqual((ids[1],ids[4],why[1]),(1,2,"tie"))

    def test_all_tied(self):
        b = [self.b[0],[10,10,20,20],[80,80,90,90]]
        ids,_ = select(b,np.ones((2,3)),np.ones(2,bool))
        self.assertEqual(ids,[0]*6)

    def test_unique_action_without_largest(self):
        b = [self.b[0],[10,10,20,20],[80,80,90,90]]
        ids,_ = select(b,self.l[:2],np.ones(2,bool))
        self.assertEqual(ids,[0,2,0,0,2,0])

    def test_sentinel(self):
        a = gather(np.array([[0,1],[2,0]]),np.array([2,1]),np.array([3,4,7]))
        np.testing.assert_array_equal(a,[[0,7],[4,0]])

    def test_reject_cross_view(self):
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            gather(np.array([[3,1]]),np.array([2,1]),np.ones(3))

    def test_reject_score(self):
        self.l[0,1] = np.nan
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            select(self.b,self.l,np.ones(3,bool))
