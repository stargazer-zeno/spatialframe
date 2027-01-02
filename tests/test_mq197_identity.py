"""Verify the scalar reduction used by the MQ197 post-hoc identity check."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq197_identity import LAM, RATIO


class Equivalence(unittest.TestCase):
    def test_loss(self):
        gen = np.random.default_rng(60)
        w = gen.normal(size=5)
        f = gen.normal(size=(50,4))@w[:-1]+w[-1]
        y = gen.normal(size=len(f))
        regularizer = LAM*np.sum(w[:-1]**2)
        a = ((f-y)**2+2/3*f**2).mean()+regularizer
        b = RATIO*((f/RATIO-y)**2).mean()+regularizer+(1-RATIO)*(y*y).mean()
        self.assertAlmostEqual(a,b,places=12)

    def test_intercept(self):
        x = np.stack([np.arange(12),np.ones(12)],axis=-1)
        y = np.sin(x[:,0])
        penalty = LAM*len(x)*np.diag([1.,0.])
        d = np.linalg.solve((5/3)*x.T@x+penalty,x.T@y)
        scalar = np.linalg.solve(x.T@x+RATIO*penalty,x.T@y)
        np.testing.assert_allclose(d/RATIO,scalar,atol=1e-11,rtol=0.)
