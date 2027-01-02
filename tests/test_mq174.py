"""Exercise MQ174 cohort matching, geometry, routing and paired inference.

python -B -m unittest discover -s tests -p 'test_mq174*.py' -v
All inputs synthetic. No training references, cameras or models required.
"""
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq174_audit import probability
from mq174_policy import route,readout,compose
from mq174_roster import overlap
from mq174_stats import evaluate,grouped


class Direction(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[20.,52.],[100.,57.]])
        self.pts=np.array([[70.,10.,1],[60.,10.,1],[70.,35.,1],[60.,35.,1]])
        z=np.full((80,120),4.)
        z[6:15,56:65]=5.8
        z[6:15,66:75]=2.2
        z[54:61,96:105]=3.8
        self.z=np.stack([z,z[:,::-1]])

    def read(self,cat="step",h=1,pol=1):
        return readout(self.z,[100,100],self.xy,self.pts,cat,h,pol)[1]

    def test_equal_information(self):
        for c,b in product([-1,0,1],repeat=2):
            self.assertEqual(route("step",[1,c,0,b])[-2:],[b,c])
            self.assertEqual(route("board",[1,c,0,b])[-2:],[c,b])

    def test_reverse(self):
        v=self.read()
        self.assertEqual(v.tolist(),[1,1,1,-1,-1,1])
        np.testing.assert_array_equal(self.read("board")[-2:],v[-2:][::-1])

    def test_single_conversion(self):
        np.testing.assert_array_equal(self.read(h=-1),-self.read())
        np.testing.assert_array_equal(self.read(pol=-1),-self.read())
        np.testing.assert_array_equal(self.read(h=-1,pol=-1),self.read())

    def test_missing_shoulders(self):
        self.pts[0,2]=0
        self.assertEqual(self.read().tolist(),[1,1,0,0,0,1])
        self.assertEqual(self.read("board").tolist(),[1,1,0,0,1,0])

    def test_mirror_disagreement(self):
        self.z[1,54:61,15:24]=7
        self.assertEqual(self.read()[1],0)

    def test_height_tie(self):
        self.xy[:,1]=12
        with self.assertRaises(ValueError):
            self.read()

    def test_unknown_cue(self):
        with self.assertRaises(ValueError):
            self.read("other")

    def test_fallback(self):
        base=np.array([[1,0,1],[-1,-1,-1]])
        v=compose(base,np.array([1]),np.array([[-1,1,1,0,0,1]]))
        np.testing.assert_array_equal(v[0],np.tile(base[0],(6,1)))
        np.testing.assert_array_equal(v[1,4],base[1])

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            compose(np.ones((2,3)),np.array([0]),-np.ones((1,6)))

    def test_overlapping_groups(self):
        x=dict(sha=np.arange(5),source=np.arange(5),group=np.array([4,4,4,9,10]))
        v=overlap(x,dict(new=[0,1,3]),dict(old=[2,4]))["new"]["old"]
        self.assertEqual(v["sha"]["rows"],0)
        self.assertEqual(v["group"],dict(rows=2,distinct=1))


class Effects(unittest.TestCase):
    def test_zero(self):
        r=grouped(np.array([1,-1]),np.array([4,4]))
        self.assertEqual((r["p"],r["net_leave_one"],r["ci95_pp"]),(1,None,[0.,0.]))

    def test_clustered(self):
        d=np.array([1,1,1,0])
        g=np.array([0,0,1,2])
        r=grouped(d,g)
        self.assertEqual(r["p"],probability([2,1,0]))
        self.assertEqual(r["p"],.5)
        self.assertEqual(r["net_leave_one"],[1,3])

    def test_complete_design(self):
        idx=np.arange(1,37,2)
        cat=np.array(["board","step"]*31)[:61]
        cat[idx[:10]]="board"
        base=np.ones((61,3),int)
        t=np.array([route(c,[1,1,0,-1]) for c in cat[idx]])
        x=dict(main=idx,category=cat,tools=t,votes=base,group=np.arange(61)%13,
               answer=compose(base,idx,t),shared=np.zeros(61,bool))
        y=np.ones(61,int)
        y[idx[10:]]=-1
        r=evaluate(x,y,np.array([53]*3))
        self.assertEqual(r["all61"]["R"]["correct"],[61]*3)
        self.assertEqual(r["all61"]["S"]["correct"],[43]*3)
        self.assertEqual(r["sections"]["main"]["pairs"]["RS"]["net"],18)
        self.assertEqual(r["sections"]["board"]["pairs"]["BC"]["net"],-10)
        self.assertEqual(r["sections"]["step"]["pairs"]["BC"]["net"],8)
        self.assertEqual(r["sections"]["main"]["methods"]["I"]["correct_fallback"],10)
        self.assertEqual(r["sections"]["linked"]["n"],0)
