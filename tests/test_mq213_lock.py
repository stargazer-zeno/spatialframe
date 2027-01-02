"""Exercise MQ213 flipping, direct classification and fixed ankle controls."""
import unittest
import numpy as np
from mq213_lock import routes


class Switch(unittest.TestCase):
    def setUp(self):
        self.a = np.tile([1,-1],(2,3,1))
        self.old = np.tile([1,-1,-1,-1],(10,2,3,1))
        self.logits = np.zeros((2,2,3,2))
        self.good = np.ones((2,3),bool)

    def result(self):
        return routes(self.logits,self.a,self.old,self.good)

    def test_zero(self):
        p = self.result()
        np.testing.assert_array_equal(p[0],p[1])
        self.assertEqual(p[2,0,0].tolist(),[1,-1,-1,-1])

    def test_two_axes(self):
        self.logits[0,1,0,1] = .1
        self.logits[0,1,1,0] = 1
        self.assertEqual(self.result()[0,1].tolist(),[[1,-1,1,1],[1,-1,-1,-1],[1,-1,-1,1]])

    def test_history(self):
        self.old[5,:,:,2] = 1
        self.assertEqual(self.result()[5,1,1].tolist(),[1,-1,1,-1])

    def test_missing(self):
        self.good[1,0] = False
        np.testing.assert_array_equal(self.result()[:,1,0],0)
