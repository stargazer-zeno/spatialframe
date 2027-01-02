"""Test the frozen MQ199 intervention rules with synthetic boxes and joints."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq189_measure import JOINTS
from mq199_data import blend, pick


class Inputs(unittest.TestCase):
    def setUp(self):
        self.ref = np.arange(16).reshape(8,2).astype(float)+4
        p = np.ones((133,3))
        p[JOINTS,:2] = self.ref
        q = p.copy()
        q[:,:2] += 40
        self.row = dict(boxes=[[0,0,110,110],[30,30,100,100],[0,0,25,25]],
                        choices={"largest":[1,"proposal"]},info={"people":2},
                        joints=[p,q,p])

    def test_replace(self):
        self.assertEqual(pick(self.row,self.ref),(-1,1,2))

    def test_keep(self):
        self.row["choices"]["largest"][0] = 2
        self.assertEqual(pick(self.row,self.ref),(1,2,2))

    def test_ambiguity(self):
        self.row["boxes"][1][:2] = [0,0]
        self.assertEqual(pick(self.row,self.ref),(0,1,1))

    def test_disagree(self):
        self.row["joints"][2][5,2] = .49
        self.assertEqual(pick(self.row,self.ref),(0,1,1))

    def test_overflow(self):
        self.row["info"]["people"] = 9
        self.assertEqual(pick(self.row,self.ref),(0,1,1))

    def test_subsets(self):
        x = np.zeros_like(self.ref)
        for bit in range(8):
            z = blend(x,self.ref,bit)
            for k,part in enumerate((slice(0,4),slice(4,6),slice(6,8))):
                np.testing.assert_array_equal(z[part],(self.ref if bit & 2**k else x)[part])

    def test_unchanged(self):
        x = self.ref.copy()
        result = blend(x,x+1,7)
        result[2] = -1
        np.testing.assert_array_equal(x,self.ref)


if __name__=="__main__":
    unittest.main()
