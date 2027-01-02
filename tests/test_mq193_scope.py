"""Check that the historical distance and sampling boundaries are unchanged."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from mq180_stats import selections


class Scope(unittest.TestCase):
    def test_100mm_and_sparse(self):
        y = np.full((5,3,2),100.)
        y[:4,2,0] *= -1
        y[1,0,0] = 99.9999
        y[2,:,1] = 99.9999
        v = np.ones((5,3),bool)
        v[4,1] = False
        a = dict(valid=v,frame=np.array([50,0,0,99,0]))
        m = {k:np.flatnonzero(keep).tolist() for k,_,keep in selections(dict(targets=y),a)}
        self.assertEqual(m["LR_reverse"],[0,3])
        self.assertEqual(m["sparse_reverse"],[0])
        self.assertEqual(m["LR_same"],[4])
        self.assertNotIn(4,m["LM_same"])
        self.assertEqual(m["all"],list(range(5)))
