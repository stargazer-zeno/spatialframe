"""Check historical binary replay, grouping and the distinction between axes."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq195_score import stratum, replay, grouped, partitions, same


class Counter(unittest.TestCase):
    def test_unanswered_anchor(self):
        x = np.zeros((1,2,3),int)
        with self.assertRaises(ValueError):
            replay(x,x.astype(bool),x)

    def test_complement(self):
        x = np.array([[[1,0,-1]],[[-1,0,1]]])
        h = x==1
        y = -x
        same(replay(x,h,y),y==1)

    def test_sample_weighted(self):
        d = np.array([1,-1,0,1,0],int)
        r = grouped(d,np.array([0,0,0,1,1]))
        same([r["total"],r["active"],r["groups"],r["pp"]],[1,1,2,20])
        same(r["leave_pp"],[0,50])

    def test_degenerate(self):
        r = grouped(np.zeros(4,int),np.arange(4))
        same(r["interval_pp"],[0,0])
        self.assertEqual(r["p"],1)

    def test_axis_move(self):
        x = np.ones((5,7),int)
        x[:2,6] = -1
        x[0,1] = x[2,1] = -1
        x[3,1] = 0
        x[4,0] = 0
        a = dict(partitions(x))
        same(a["axes_differ"],[0,1])
        same(a["axes_agree"],[2,3])
        same(a["away_B"],[2])
        same(a["toward_B"],[0])

    def test_unsupported(self):
        a = np.ones((2,8,3),int)
        t = np.ones((2,7),int)
        t[0,1] = 0
        a[0,1] = a[0,-1] = [1,-1,0]
        r = stratum(a==1,t,a,np.array([0,1]))
        row = r["methods"]["G"]
        same(row["unanswered"],[0,0,1])
        self.assertEqual(row["direct"],1)
        same(r["contrasts"]["G-C"]["loss"],[0,1,1])
        self.assertEqual(r["contrasts"]["G-C"]["common_loss"],0)
