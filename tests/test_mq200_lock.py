"""Unit checks of MQ200 single-view indexing and retained embeddings."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq200_lock import map_choices, validate


class Lock(unittest.TestCase):
    def test_map(self):
        a = np.array([[1,1],[2,3],[1,2]])
        np.testing.assert_array_equal(map_choices(a,np.array([1,3,2])),[[0,2,4],[0,3,5]])

    def test_exclude_frame(self):
        for candidate in (0,3,-1,1.5):
            with self.assertRaises(ValueError):
                map_choices(np.array([[candidate]]),np.array([2]))

    def test_cosine(self):
        x = np.eye(2,512)
        t = np.eye(3,512)
        self.assertEqual(validate((x,t,2),2*np.eye(2,3)),0.)

    def test_swapped(self):
        with self.assertRaises(ValueError):
            validate((np.eye(2,512),np.eye(3,512),2),2*np.eye(2,3)[::-1])


if __name__=="__main__":
    unittest.main()
