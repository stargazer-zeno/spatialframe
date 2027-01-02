"""Check all conditioned outputs independently of the trained weights."""
import unittest
import numpy as np
from mq212_lock import routes


class Layout(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((2,3,10,3))
        self.q[:,:,3,1] = -1
        self.q[:,:,5,0] = 1
        self.q[:,:,1,2] = -1
        self.q[:,:,9,2] = 1
        self.d = np.ones((2,3,4))
        self.d[0] = [-1,1,1,-1]
        self.d[1] = [1,-1,-1,1]
        self.a = np.tile([1,-1],(3,1))
        self.k = np.tile([-1,1],(6,3,1))
        self.valid = np.ones(3,bool)

    def outputs(self):
        return routes(self.q,self.d,self.a,self.k,self.valid)

    def test_order(self):
        self.assertEqual(self.outputs()[:,0].tolist(),[[-1,1,-1,1],[-1,1,1,-1],
            [-1,1,1,-1],[-1,1,1,-1],[-1,1,-1,1],[1,-1,-1,1]]+[[1,-1,1,-1]]*4)

    def test_contrasts(self):
        self.d[0,:,1] = -3
        self.assertEqual(self.outputs()[:4,1,3].tolist(),[1,-1,-1,1])

    def test_missing_all(self):
        self.valid[2] = False
        np.testing.assert_array_equal(self.outputs()[:,2],0)

    def test_axis(self):
        self.q[0,:,5] = 0
        self.assertEqual(self.outputs()[0,1].tolist(),[0,1,-1,0])
