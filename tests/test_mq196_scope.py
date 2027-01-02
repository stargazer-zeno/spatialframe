"""Check that both routing controls preserve task strata and fallback slots."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq196_views import clean, prompts, decoded, permute
from numpy.testing import assert_array_equal as same


class Shuffle(unittest.TestCase):
    def test_strata(self):
        x = np.array([1,0,-1,0,1,1])
        y = permute(x,np.array(list("aaaaba")),np.array(list("fffffl")))
        same(y[:,:4].sum(1),0)
        same(y[:,2],-1)
        same(y[:,4:],1)
        self.assertTrue((x[0]!=y[:,0]).any())

    def test_identity(self):
        x = np.array([1,0,-1,0])
        y = permute(x,np.arange(4),np.arange(4))
        same(y,np.tile(x,(10000,1)))

    def test_repeat(self):
        x = np.arange(10)%2
        args = (x,x*0,x*0)
        same(permute(*args),permute(*args))

    def test_illegal(self):
        with self.assertRaises(ValueError):
            permute(np.array([3]),np.array(["a"]),np.array(["b"]))
