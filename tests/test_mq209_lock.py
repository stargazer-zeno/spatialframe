"""Synthetic tests for MQ209 paired-view ordering and geometry votes.

Run unittest discovery with test_mq209_lock.py. No source media required.
"""
import unittest
import numpy as np
from mq209_lock import ordering,routes


class Data(unittest.TestCase):
    def setUp(self):
        self.who = np.concatenate([np.repeat(np.arange(13),n) for n in (5,10,6)])

    def test_permutation(self):
        order,index = ordering(self.who,list(range(273)),list(range(546)))
        np.testing.assert_array_equal(self.who[order],np.repeat(np.arange(13),21))
        np.testing.assert_array_equal(self.who.repeat(2)[index],np.repeat(np.arange(13),42))
        np.testing.assert_array_equal(index[::2]//2,order)
        np.testing.assert_array_equal(index[::2]+1,index[1::2])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            ordering(self.who,list(range(273)),list(range(545))+[0])

    def test_swap_and_mask(self):
        q = np.zeros((2,10,3))
        q[:,3,1] = -1
        q[:,5,0] = 1
        q[:,1,2] = 1
        y = routes(q,np.ones((2,2,2)),np.zeros((2,2)),np.array([True,False]))
        np.testing.assert_array_equal(y[:,1],0)
        np.testing.assert_array_equal(y[0,0],[1,-1])
        np.testing.assert_array_equal(y[4,0],[1,1])
        np.testing.assert_array_equal(y[5,0],[-1,-1])
        np.testing.assert_array_equal(y[6,0],[-1,1])
        np.testing.assert_array_equal(y[3,0],0)
