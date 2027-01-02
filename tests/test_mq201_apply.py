"""Test MQ201 geometry and two-sided fallback. Use unittest discovery."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq201_apply import mapped, combine


class TestGate(unittest.TestCase):
    def setUp(self):
        a = np.zeros((1,3,8,3))
        a[...,0] = np.arange(8)
        a[:,1,:,0] += 2
        a[:,2,:,0] += 4
        a[...,2] = .5
        self.q = a
        self.ok = np.ones((1,8),bool)

    def run_case(self):
        return combine(mapped(self.q,16),self.ok,(16,9))

    def test_flip(self):
        a = mapped(self.q,16)
        self.assertEqual(a[0,1,4,0],8)
        self.assertEqual(a[0,1,5,0],9)
        np.testing.assert_array_equal(mapped(a,16),self.q)

    def test_groupwise(self):
        z,gate,_ = self.run_case()
        self.assertTrue(gate.all())
        np.testing.assert_array_equal(z[:,0,4,0],[4,5,6,5,6])
        np.testing.assert_array_equal(z[:,0,2,0],[2,2,2,3,2])

    def test_single_low(self):
        self.q[0,1,5,2] = .499
        z,gate,_ = self.run_case()
        self.assertFalse(gate[0,1,2])
        np.testing.assert_array_equal(z[:,0,4,0],[4,4,4,4,6])
        self.assertEqual(z[3,0,2,0],3)

    def test_fallback(self):
        self.q[0,0,4,0] = 16
        self.ok[0,4] = False
        z,gate,_ = self.run_case()
        self.assertFalse(gate[0,:,2].any())
        np.testing.assert_array_equal(z[:,0,5,0],[5]*5)

    def test_invalid(self):
        self.q[0,1,2,0] = np.nan
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            self.run_case()

    def test_bottom_edge(self):
        self.q[0,2,4,1] = 9
        z,gate,_ = self.run_case()
        self.assertFalse(gate[0,2,2])
        self.assertEqual(z[4,0,5,0],5)
