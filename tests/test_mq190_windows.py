"""Check post hoc window transitions and paired effects on signed synthetic arrays."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq190_windows import changes


class Windows(unittest.TestCase):
    def test_four_patterns(self):
        s = np.ones((2,8,2),int)
        s[1,0,0],s[0,2,0],s[1,4,0] = 0,0,-1
        z = np.ones((2,8,9),int)
        z[0,0,2],z[1,2,2],z[1,4,2] = -1,-1,-1
        r = changes(z,np.ones((8,9),int),s,np.ones((8,2),int))
        for key,expected in (("loss_only",[1,1,0]),("add_only",[1,0,1]),
                             ("flip_only",[1,0,1]),("unchanged",[1,0,0])):
            self.assertEqual(r["pattern"][key],expected)
        self.assertEqual(r["on_common"],[14,13])

    def test_missing_both(self):
        z = np.zeros((2,4,9),int)
        s = np.zeros((2,4,2),int)
        r = changes(z,np.ones((4,9),int),s,np.ones((4,2),int))
        self.assertEqual(r["missing"],[8,8])
        self.assertEqual(r["no_sign_views"],[4,4])

    def test_no_aligned_times(self):
        r = changes(np.empty((2,0,9)),np.empty((0,9)),np.empty((2,0,2)),np.empty((0,2)))
        self.assertEqual(r["times"],0)
        self.assertEqual(r["D"],[0,0])

    def test_reject_non_depth_changes(self):
        z = np.ones((2,2,9),int)
        z[0,0,2] = -1
        with self.assertRaises(AssertionError):
            changes(z,z[1],np.ones((2,2,2),int),np.ones((2,2),int))
