"""Synthetic raster and support checks for the MQ192 seven-point estimator."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq192_geometry import along, read, orientation, stable, sample, variants, verify_line, same


def scene():
    t = np.arange(320,dtype=float)
    z = np.tile((1/(1.-t/500)).astype(np.float32),(256,1))
    return np.stack((z,z[:,::-1]))


class Shin(unittest.TestCase):
    def test_up_down_flat(self):
        u = np.arange(1,8)/8
        d = np.column_stack((1/(1-u*.1),1/(1+u*.1)))
        same(orientation(d),[1,-1])
        same(orientation(np.ones((7,2))),[0,0])

    def test_outlier(self):
        d = np.repeat((1/(1-np.arange(1,8)*.02))[:,None],2,axis=1)
        d[0,0] = 100
        same(orientation(d),[1,1])
        same(orientation(d[[0,-1]]),[-1,1])

    def test_orientation_invalid(self):
        d = np.ones((7,2))
        d[-1] = 1.1
        for v in (np.nan,np.inf,1e-4,1e4,0,-2):
            d[3,0] = v
            same(orientation(d[[0,-1]]),[1,1])
            same(orientation(d),[0,0])

    def test_zero_and_repeated(self):
        k = np.array([2.,3.])
        self.assertIsNone(along(k,k))
        line = along(k,k+[4.,0.])[0]
        self.assertIsNone(read(scene(),line,11)[0])
        self.assertIsNotNone(read(scene(),line[[0,-1]],11)[0])

    def test_reflection(self):
        g = scene()
        v,_ = read(g,np.array([[24.,25.],[250.,25.]]),11)
        same(v[:,0],v[:,1])
        self.assertEqual(stable(orientation(v)),1)
        g[1] = g[0]
        v,_ = read(g,np.array([[24.,25.],[250.,25.]]),11)
        self.assertEqual(stable(orientation(v)),0)

    def test_edges(self):
        g = scene()
        v,_ = read(g,np.array([[.5,.5],[319.8,255.8]]),11)
        same(v[:,0],v[:,1])
        self.assertEqual(v[0,0],np.median(g[0,:12,:12]))
        self.assertEqual(v[1,0],np.median(g[0,-12:,-12:]))
        for x in (-.01,320,np.nan):
            self.assertIsNone(read(g,np.array([[x,0],[1,2]]),11)[0])

    def test_normals(self):
        k,a = np.array([41.,65.]),np.array([240.,120.])
        base,pos,neg = along(k,a)
        r,q,p = along(a,k)
        for x,y in ((r,base),(p,pos),(q,neg)):
            np.testing.assert_allclose(x[::-1],y)
            np.testing.assert_allclose(np.linalg.norm(y-base,axis=1),0 if y is base else 45)
        for i in range(6):
            same(verify_line(scene(),k,a,i),[1,1])
            same(verify_line(scene(),a,k,i),[-1,-1])

    def test_shin_order(self):
        points = np.array([[25.,100.],[290.,128.],[290.,100.],[25.,128.]])
        old = np.tile([1,-1],(2,2,1))
        obs,z,touch = sample(scene(),points,np.ones(4,bool),old)
        same(stable(obs),np.tile([1,-1],(6,1)))
        same(touch,False)
        self.assertEqual(z.shape,(6,2,7,2))

    def test_invalid_joint(self):
        points = np.array([[25.,100.],[290.,128.],[290.,100.],[25.,128.]])
        obs,_,_ = sample(scene(),points,np.array([1,0,1,1],bool),np.tile([1,0],(2,2,1)))
        same(stable(obs),np.tile([1,0],(6,1)))

    def test_support(self):
        s = np.array([[1,-1],[1,1],[0,1],[-1,1],[-1,1],[0,0]])
        b = variants(s)
        same(b[6:8],[s[0],s[3]])
        same(b[10:12],[[0,1],[0,1]])
        same(b[16:],0)
        self.assertEqual(b.shape,(22,2))

    def test_overlap(self):
        g = scene()
        xy = np.array([[20.,30.],[42.,52.]])
        self.assertTrue(read(g,xy,11)[1])
        self.assertFalse(read(g,xy+[[0,0],[0,1]],11)[1])

    def test_legacy_mismatch(self):
        xy = np.array([[25.,100.],[290.,128.],[290.,100.],[25.,128.]])
        with self.assertRaises((ValueError,AssertionError)):
            sample(scene(),xy,np.ones(4,bool),np.zeros((2,2,2),int))
