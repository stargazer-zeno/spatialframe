"""Check the MQ211 target definition with synthetic poses via unittest discovery."""
import unittest
import numpy as np
from mq211_data import knees, values
from mq211_train import code, original


class Knee(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((2,3,10,3))
        self.q[:,:,3,1] = -2
        self.q[:,:,5,0] = 1
        self.q[:,:,1,2] = 1
        self.q[:,:,8,2] = 3
        self.q[1,:,5,0] = -1

    def test_opposed(self):
        np.testing.assert_array_equal(knees(self.q),-3*values(self.q))
        self.assertEqual(knees(self.q)[1,0].tolist(),[3,3])

    def test_independent(self):
        ans = knees(self.q)
        self.q[:,:,:2] = -55
        np.testing.assert_array_equal(knees(self.q),ans)
        np.testing.assert_array_equal(knees(self.q+8),ans)

    def test_camera_when_degenerate(self):
        self.q[:,:,5] = 0
        x = knees(self.q)
        np.testing.assert_array_equal(x[:,:,0],0)
        np.testing.assert_array_equal(x[:,:,1],3)

    def test_trunk_twist(self):
        self.q[:,:,3] = [0,0,1]
        self.q[:,:,9,1] = 7
        self.assertEqual(knees(self.q)[0,0].tolist(),[7,3])

    def test_version(self):
        self.assertNotEqual(original(),code())
