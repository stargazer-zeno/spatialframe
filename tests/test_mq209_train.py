"""MQ209 synthetic geometry, training isolation and checkpoint restart tests.

Run unittest discovery with test_mq209_train.py, without GPU or archives.
"""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from mq209_data import values,normalize,axes,select
from mq209_train import schedule,pair,checkpoint,read,restore,advance,losses


class Geometry(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((2,10,3))
        self.q[:,3,1] = -2
        self.q[:,5,0] = 1
        self.q[:,1,2] = 4
        self.q[1,5,0] = -1

    def test_direction(self):
        x,s = normalize(self.q)
        np.testing.assert_array_equal(s,2)
        np.testing.assert_array_equal(values(x),[[2,-2],[-2,-2]])

    def test_units(self):
        a,_ = normalize(self.q*3+7)
        np.testing.assert_array_equal(a,normalize(self.q)[0])

    def test_degenerate(self):
        self.q[:,5] = 0
        np.testing.assert_array_equal(axes(self.q)[2],False)
        np.testing.assert_array_equal(values(self.q),[[0,-4],[0,-4]])
        with self.assertRaises(ValueError):
            normalize(self.q*0)

    def test_held(self):
        x = np.repeat(np.arange(13),6)
        self.assertEqual(len(select(x,7)),72)
        self.assertFalse((x[select(x,7)]==7).any())
        with self.assertRaises(ValueError):
            select(x,13)


@unittest.skipUnless(find_spec("torch"),"torch environment required")
class Fit(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch

    def test_schedule(self):
        people = np.repeat(np.arange(13),5)
        ix,key = schedule(self.t,people,9)
        self.assertEqual(ix.shape,(512,512))
        self.assertFalse((people[ix.numpy()]==9).any())
        self.assertEqual(schedule(self.t,people,9)[1],key)

    def test_objectives(self):
        t = self.t
        x = t.ones((3,32))
        y = t.zeros_like(x)
        q = x.clone()
        q[:,:30] = 100
        self.assertEqual([float(v) for v in losses(x,q,y)],[1,1,1])

    def test_restart(self):
        t = self.t
        m = pair(t,"cpu",101)
        x,y = t.randn(15,16),t.randn(15,32)
        batches = t.randint(15,(6,5))
        history = advance(t,m,x,y,batches[:3])
        with TemporaryDirectory() as directory:
            p = Path(directory)/"trial.pt"
            checkpoint(t,p,dict(step=3),m,history)
            more = advance(t,m,x,y,batches[3:])
            other = pair(t,"cpu",99)
            restored = restore(t,other,read(t,p,dict(step=3)))
            self.assertTrue(t.equal(restored,history))
            self.assertTrue(t.equal(advance(t,other,x,y,batches[3:]),more))
            for a,b in zip(m[:2],other[:2],strict=True):
                self.assertTrue(all(t.equal(i,j) for i,j in zip(a.parameters(),b.parameters())))
            with self.assertRaises(ValueError):
                read(t,p,dict(step=4))
            with p.open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                read(t,p)
