"""Test MQ205 temporal indexing and disjoint clip/image checks.

Run unittest discovery with test_mq205_sample.py before pose acquisition.
"""
import unittest
import numpy as np
from mq205_sample import timing,check,CLIPS,PILOT,OLD_CLIPS,middle


class Sampling(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(len(set(CLIPS)),130)
        self.assertFalse(set(CLIPS)&set((*PILOT,*OLD_CLIPS)))
        self.assertEqual([sum(c//30==h for c in CLIPS) for h in range(13)],[10]*13)

    def test_even_and_odd(self):
        self.assertEqual([middle(n) for n in (1,50,51,100,101,150,151)],[0,0,1,1,1,1,2])

    def test_offset_into_stream(self):
        d = dict(clip=np.array([0,1,1,1,1,2]),frame=np.array([0,0,50,100,150,0]),
                 counts=np.array([10,151,14]),subject=np.zeros(6,dtype=int))
        self.assertEqual(timing(d,1),(2,3,8))

    def test_unique(self):
        check(list(range(260)),[260])

    def test_overlap(self):
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            check(list(range(260)),[259])

    def test_duplicate(self):
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            check(list(range(259))+[0],[])
