"""Paired metrics for the MQ200 actor experiment. Synthetic data only."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq200_stats import metrics, uniform, location, count_pairs


class Counts(unittest.TestCase):
    def test_uniform(self):
        n = np.array([2,3])
        y = np.ones((1,2,3),int)
        p = np.array([[1,0,1],[0,0,-1],[1,0,0],[-1,0,0],[1,0,0]])
        q,o = uniform(n,p,y)
        np.testing.assert_allclose(q.prod(1),[[1/3,0,0]])
        np.testing.assert_allclose(o.prod(1),[[1/2,0,0]])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            uniform(np.array([0,1]),np.zeros((1,3)),np.zeros((1,2,3)))

    def test_support(self):
        old = np.array([[1,1],[-1,1],[1,1]])
        new = np.array([[1,0],[1,1],[1,1]])
        s = metrics(new,old,np.ones_like(old),np.array([0,1,1]),True)
        self.assertEqual([s[k] for k in ("gain","loss","common","gain_common","loss_common")],
                         [1,1,2,1,0])
        self.assertEqual(s["macro_pp"],-25.)

    def test_status(self):
        f = np.array([-1,1,0,1])
        s = location(f,-f,np.array([[1,2],[2,1],[1,1],[2,1]]),np.array([1,1,1,0],bool))
        self.assertEqual([s[k] for k in ("changed","agree","conflict","uncertain","fixed","lost")],
                         [2,1,1,1,1,1])

    def test_within(self):
        s = count_pairs(np.array([[1,2,3],[1,2,3]]),np.array([[2,1,2],[2,3,4]]),
                        np.array([True,False]))
        self.assertEqual(s,dict(concordant=1,discordant=1,ties=1))


if __name__=="__main__":
    unittest.main()
