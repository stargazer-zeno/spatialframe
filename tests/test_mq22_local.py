"""Check MQ22 matching capacity and boundary geometry from synthetic masks.

Usage: python -B -m unittest discover -s tests -p 'test_mq22_local.py' -v.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq22_local import capacity,dilate,summary


def exhaustive(nodes):
    if len(nodes)<2:
        return 0
    a = nodes[0]
    best = exhaustive(nodes[1:])
    for i,b in enumerate(nodes[1:],1):
        if a[0]!=b[0] and any(x!=y for x in a[1] for y in b[1]):
            best = max(best,1+exhaustive(nodes[1:i]+nodes[i+1:]))
    return best


class Local(unittest.TestCase):
    def test_dilation_and_borders(self):
        m = np.zeros((12,14),bool)
        m[1,0] = True
        m[8,8] = True
        yy,xx = np.indices(m.shape)
        expected = ((abs(yy-1)<=3)&(xx<=3))|((abs(yy-8)<=3)&(abs(xx-8)<=3))
        np.testing.assert_array_equal(dilate(m),expected)
        self.assertEqual(m.sum(),2)

    def test_shared_resources_by_search(self):
        for owners in ("11223","11112","12345"):
            for presence in product([[],[0],[1],[0,1]],repeat=len(owners)):
                nodes = list(zip(owners,presence))
                rows = [dict(name="item",video=p+"_"+str(i),screen=bit)
                        for i,(p,options) in enumerate(nodes) for bit in options]
                self.assertEqual(capacity(rows,"video")["pairs"],exhaustive(nodes))

    def test_each_person_spent_once_per_name(self):
        rows = [dict(name="item",person=str(p),screen=k) for k in (0,1) for p in range(5)]
        self.assertEqual(capacity(rows,"person"),dict(names=1,pairs=2))
        self.assertEqual(capacity(rows[:5],"person"),dict(names=0,pairs=0))
        self.assertEqual(summary([])["wins_ties_losses"]["adjacent"],[0,0,0])

    def test_person_matching_exhaustive(self):
        for presence in product([[],[0],[1],[0,1]],repeat=5):
            nodes = list(enumerate(presence))
            rows = [dict(name="object",person=str(i),screen=bit) for i,items in nodes for bit in items]
            self.assertEqual(capacity(rows,"person")["pairs"],exhaustive(nodes))
