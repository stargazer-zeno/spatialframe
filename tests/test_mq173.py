"""Synthetic MQ173 tests. Run unittest discover -s tests -p 'test_mq173.py'.

Exercise geometry, reflection and fallback without any image or QA archive.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq173_geometry as g


class BodyFrame(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[19.,44.],[60.,44.]])
        self.j=np.array([[55,8,1],[25,8,1],[51,25,1],[29,25,1]],float)
        self.z=np.full((56,80),5.)
        self.z[40:49,:40]=4.
        self.z[40:49,40:]=6.

    def read(self):
        return g.observe(self.z,40,self.xy,self.j)

    def test_non_square(self):
        np.testing.assert_allclose(g.lift([639,0],.5,[640,360],320),
                                   [319.5/640,-179.5/640,.5])

    def test_front(self):
        v=self.read()
        self.assertEqual([v[k] for k in ("image","facing","body","camera")],[1,1.,-2.,-2.])

    def test_back(self):
        self.j=self.j[[1,0,3,2]]
        v=self.read()
        self.assertEqual([v[k] for k in ("image","facing","body","camera")],[-1,-1.,2.,-2.])

    def test_mirror_and_polarity(self):
        z=np.stack([self.z,self.z[:,::-1]])
        v=g.rankings(z,[40,40],self.xy,self.j,[-1,-1])
        self.assertEqual(v[0],v[1])
        s=np.array([r["screen"] for r in v])
        np.testing.assert_array_equal(g.decide(s,-1,1),np.ones(6))
        np.testing.assert_array_equal(g.decide(s,-1,-1),-np.ones(6))

    def test_disagreement(self):
        z=np.stack([self.z,self.z])
        v=g.rankings(z,[40,40],self.xy,self.j,[1,-1])
        np.testing.assert_array_equal(g.decide(np.array([r["screen"] for r in v]),1,1),np.zeros(6))

    def test_side_equal_depth(self):
        p=np.array([[0,-1,4],[0,-1,6],[0,1,4],[0,1,6]],float)
        F=g.axis(p)
        np.testing.assert_allclose(F,[-1,0,0])
        self.assertLess(np.dot([1,0,0],F),0)
        self.assertEqual(g.orientation(p[:,:2]),0)

    def test_half_pixel_restore(self):
        z=np.tile(np.arange(1.,81),(56,1))
        xy=np.array([[12.5,31.],[44.,31.]])
        v=g.rankings(np.stack([z,z[:,::-1]]),[40,40],xy,self.j,[1,1])
        self.assertEqual(v[0]["camera"],-32.)
        self.assertEqual(v[1]["camera"],-32.)
        self.assertEqual(g.sample(z,(0.,0.)),1.5)

    def test_low_confidence(self):
        self.j[1,2]=.49
        v=self.read()
        self.assertIsNone(v["body"])
        self.assertEqual(v["camera"],-2.)
        self.assertEqual(v["image"],0)

    def test_inclusive(self):
        self.j[:,2]=.5
        self.assertTrue(self.read()["torso"])

    def test_missing_shoulder_depth(self):
        self.z[5:12,50:60]=1e4
        v=self.read()
        self.assertEqual(v["image"],1)
        self.assertIsNone(v["body"])

    def test_nonfinite_candidate(self):
        self.z[40:49,:40]=np.nan
        self.assertIsNone(self.read()["camera"])
        self.assertIsNone(self.read()["body"])

    def test_degenerate(self):
        self.assertIsNone(g.axis(np.ones((4,3))))
        self.assertIsNone(g.axis(np.array([[0,1,2],[0,2,2],[0,3,2],[0,4,2]])))

    def test_threshold(self):
        self.assertEqual(g.signed(-1e-12),0)
        self.assertEqual(g.signed(1.01e-12),1)
        with self.assertRaises(ValueError):
            g.lift((0,0),2,(80,56),0)

    def test_bad_identity(self):
        with self.assertRaises(ValueError):
            g.decide(np.ones((2,6)),0,1)
