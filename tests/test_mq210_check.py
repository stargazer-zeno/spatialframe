"""Synthetic MQ210 transfer tests. Run unittest discovery on test_mq210_check.py."""
import unittest
import numpy as np
from mq210_apply import compare, values
from mq210_check import new_votes, restore, bounds


class Direction(unittest.TestCase):
    def setUp(self):
        q = np.zeros((13,3,10,3))
        q[:,:,3,1] = 1
        q[:,:,5,0] = 1
        q[:,:,1,2] = -1
        self.q = q
        self.raw = np.concatenate((np.ones((13,3,4)),values(q)),2)
        self.ok = np.ones(3,bool)
        self.pol = np.array([1,-1,1])

    def votes(self):
        return new_votes(self.raw,self.q,self.ok,self.pol)

    def test_polarity(self):
        np.testing.assert_array_equal(self.votes(),np.tile(self.pol[:,None],(1,6)))

    def test_invalid_pose(self):
        self.ok[0] = False
        self.assertTrue((self.votes()[0]==0).all())

    def test_invalid_axis(self):
        self.q[3,1,5] = 0
        self.raw[:,:,4:] = values(self.q)
        self.assertEqual(self.votes()[1].tolist(),[-1,-1,-1,-1,0,-1])

    def test_pool_first(self):
        self.raw[:12,0,0] = -1
        self.raw[-1,0,0] = 13
        self.raw[:,0,1] = 1e-8
        self.assertEqual(self.votes()[0,:2].tolist(),[1,0])

    def test_sign_mismatch(self):
        noisy = self.raw.copy()
        noisy[0,0,0] = -1
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            compare((self.q,self.raw),(self.q,noisy))

    def test_recover_missing(self):
        previous = np.array([[0,1,-1],[-1,-1,1],[0,1,0]])
        y = restore(previous,np.array([2,0]),np.array([[1,0],[0,-1]]))
        self.assertEqual(y[2].tolist(),[[1,1,1],[0,1,0]])
        self.assertEqual(y[1].tolist(),[[-1,-1,1]]*2)
        self.assertEqual(y[0].tolist(),[[0,1,-1],[-1,-1,-1]])

    def test_bounds_by_group(self):
        tools = np.ones((3,8),int)
        tools[:2,0] = -1
        answer = np.ones((3,9,3),int)
        answer[:2,0] = -1
        b = bounds(tools,answer,np.array([9,9,3]))["bounds"]["DB-B"]
        self.assertEqual(b["changed"],[2]*3)
        self.assertEqual(b["groups"],[1]*3)
