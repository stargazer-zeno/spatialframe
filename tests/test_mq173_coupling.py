"""Check MQ173 pose sign cancellations on a complete synthetic grid.

Run unittest discovery for test_mq173_coupling.py. Uses no project assets.
"""
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq173_coupling import partition


class SignAudit(unittest.TestCase):
    def fixture(self):
        h,g,p,c=np.array(list(product((-1,1),(-1,0,1),(-1,1),(-1,0,1)))).T
        s=np.stack((c,c*g,c,c*g,c,-c),axis=1)
        tools=s*(h*p)[:,None]
        return dict(h=h,pol=p,group=np.arange(len(c)),tools=tools,
                    screen=np.repeat(s[:,None,:],2,axis=1)),g

    def test_partition(self):
        x,g=self.fixture()
        hit=np.repeat((x["tools"][:,:,None]==1),3,axis=2)
        r=partition(x,g,hit)
        for v in r.values():
            self.assertEqual(v["n"],12)
        self.assertEqual(r["unavailable"]["image_vs_camera"]["common"],0)
        for v in ("positive","negative"):
            self.assertEqual(r[v]["image_vs_camera"],
                             dict(common=8,opposite=4,joint_gain=2,joint_loss=2))

    def test_double_mapping_detected(self):
        x,g=self.fixture()
        x["tools"][:,3]*=x["h"]
        with self.assertRaises(AssertionError):
            partition(x,g)
