"""Run the independent MQ173 geometry reader on constructed full rasters.

python -B -m unittest discover -s tests -p 'test_mq173_cross.py'
No files, models or archived measurements needed.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq173_geometry import rankings
from mq173_audit import independent


class Recount(unittest.TestCase):
    def test_pixels(self):
        rng=np.random.default_rng(20270102)
        for height,width in [(48,68),(51,67)]:
            xy=np.array([[4.5,0],[width-1.,32.]])
            for i in range(30):
                p=rng.uniform(0,1,(4,3))*[width-1,height-1,0]+[0,0,.7]
                z=rng.uniform(.2,5,(2,height,width)).astype("float32")
                f=rng.uniform(28,62,2)
                old=rng.normal(size=2)
                if i%5==0:
                    p[2,2]=.25
                if i%4==0:
                    z[0,:5,:8]=10000
                if i%6==0:
                    p[0,:2]=p[1,:2]
                for j,r in enumerate(rankings(z,f,xy,p,old)):
                    a,_=independent(z[j],f[j],j,xy,p,old[j])
                    self.assertEqual(r["screen"],a)

    def test_transverse_reversal(self):
        z=np.full((80,120),4.)
        # Body faces mostly to the left. The right candidate is slightly nearer.
        z[6:15,56:65]=5.8
        z[6:15,66:75]=2.2
        z[49:56,96:105]=3.8
        pts=np.array([[70.,10.,1],[60.,10.,1],[70.,35.,1],[60.,35.,1]])
        xy=np.array([[20.,52.],[100.,52.]])
        v=rankings(np.stack([z,z[:,::-1]]),[100,100],xy,pts,np.ones(2))
        for t in v:
            self.assertGreater(t["camera"],0)
            self.assertEqual(t["image"],1)
            self.assertLess(t["body"],0)
        self.assertEqual(v[0],v[1])
