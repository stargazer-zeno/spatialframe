"""Synthetic routing checks for MQ211. Run via unittest discovery."""
import unittest
import numpy as np
from mq211_lock import routes


class Layout(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((3,10,3))
        self.q[:,3,1] = -1
        self.q[:,5,0] = 1
        self.q[:,1,2] = -1
        self.q[:,9,2] = 1
        self.d = np.ones((2,3,2))
        self.s = -self.d.copy()
        self.s[1,:,0] = 1
        self.valid = np.ones(3,bool)

    def outputs(self):
        return routes(self.q,self.d,-self.q,self.s,self.valid)

    def test_order(self):
        self.assertEqual(self.outputs()[:,0].tolist(),[[1,-1],[-1,1],[1,1],[-1,-1],[1,-1],[-1,1]])

    def test_missing_all(self):
        self.valid[2] = False
        np.testing.assert_array_equal(self.outputs()[:,2],0)

    def test_missing_axis(self):
        self.q[:,5] = 0
        self.assertEqual(self.outputs()[:,1,0].tolist(),[0,0,1,-1,1,0])

    def test_empty_displacement(self):
        self.q[:,9] = self.q[:,8]
        self.assertEqual(self.outputs()[0,2].tolist(),[0,0])
        self.assertEqual(self.outputs()[1,2].tolist(),[-1,1])
