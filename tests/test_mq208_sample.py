"""Test the MQ208 sampling rules and overlap accounting on synthetic identifiers.

Run unittest discovery with test_mq208_sample.py before acquisition.
"""
import unittest
import numpy as np
from mq208_sample import timing,coverage,CLIPS


class Sampling(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(len(set(CLIPS)),78)
        for h in range(13):
            self.assertEqual([c%30 for c in CLIPS if c//30==h],[22,23,25,26,27,28])
        self.assertEqual(coverage(list(range(156)),[[],[],[]])["clip_overlap"],[0,0,0])

    def test_timing(self):
        d = dict(clip=np.array([0,1,1,1,1,2]),frame=np.array([0,0,50,100,150,0]),
                 counts=np.array([10,151,14]),subject=np.zeros(6,dtype=int))
        self.assertEqual(timing(d,1),(2,3,8))

    def test_duplicates(self):
        r = coverage(list(range(155))+[0],[[1],[2,3],[159]])
        self.assertEqual(r["duplicates"],1)
        self.assertEqual(r["previous_overlap"],[1,2,0])

    def test_short(self):
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            coverage([1],[[],[],[]])
