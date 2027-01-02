"""Exercise the MQ178 paired metrics, controls and masked fallback with synthetic rows.

python -B -m unittest discover -s tests -p 'test_mq178_stats.py' -v
No source images, model weights or historical answers are used.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq178_readout import merge
from mq178_stats import paired, summarize, partition, L, R, P, METHODS
from mq178_audit import verify_delta
from mq163_audit import box_hit


class Summary(unittest.TestCase):
    def setUp(self):
        self.v = np.ones((4,2,len(METHODS)),int)
        self.v[:,0,R] = [-1,1,-1,0]
        self.y = np.array([-1,1,1,-1])
        self.g = np.array(["fruit"]*3+["cup"])
        self.box = np.array([0,1,1,1],bool)
        self.z = summarize(self.v,self.y,self.g,self.box,True)

    def test_joint_cost(self):
        r = self.z["joint"]["models"]["q4"]["R"]
        self.assertEqual(r["correct"],1)
        self.assertEqual(r["empty"],1)
        self.assertEqual(r["vs_L"],dict(changed=3,fixed=0,harmed=1,net=-1))

    def test_flip_without_box(self):
        self.assertEqual(self.z["side"]["models"]["q4"]["R"]["vs_L"]["fixed"],1)
        self.assertEqual(self.z["joint"]["models"]["q4"]["R"]["vs_L"]["fixed"],0)

    def test_macro(self):
        self.assertAlmostEqual(self.z["side"]["models"]["q4"]["R"]["macro_pct"],100/3)
        self.assertAlmostEqual(self.z["joint"]["models"]["q4"]["R"]["macro_delta_pp"],-100/6)

    def test_unresolved(self):
        c = self.z["side"]["common"]["R"]
        self.assertEqual(c["both_missed"],1)
        self.assertEqual(c["both_wrong_side"],0)
        self.assertEqual(c["both_answered_missed"],0)

    def test_group_leave(self):
        r = self.z["joint"]["models"]["q4"]["R"]
        self.assertEqual(r["noun_wins_ties_losses"],[0,1,1])
        self.assertAlmostEqual(r["by_noun"]["cup"]["leave_pp"],-100/3)

    def test_partitions(self):
        z = self.v[:,0].copy()
        z[1,P] = -1
        z[2,L] = 0
        p = partition(z,np.array([1,1,1,0],bool),self.y,self.box)
        for k in ("agree","oppose","tie","absent"):
            self.assertEqual(p[k]["n"],1)
        self.assertEqual(p["agree"]["side"]["fixed"],1)
        self.assertEqual(p["agree"]["joint"]["fixed"],0)

    def test_pair_recount(self):
        l,r = self.v[:,0,L],self.v[:,0,R]
        v = paired(r,l,self.y,self.box)
        d = verify_delta(v,r,l,(r==self.y)&self.box,(l==self.y)&self.box)
        np.testing.assert_array_equal(d,[0,0,-1,0])

    def test_no_geometry(self):
        q = [0,0,2,2]
        self.assertFalse(box_hit(None,q))
        self.assertTrue(box_hit([0,0,1,2],q))
        self.assertFalse(box_hit([0,0,1,1],q))

    def test_not_replacing_proxy(self):
        with self.assertRaises(ValueError):
            summarize(self.v,np.zeros(4,int),self.g,self.box,False)


class Merge(unittest.TestCase):
    def fixture(self,ix,h):
        v = -np.ones((4,5),int)
        fee = np.full((4,5),6)
        fee[1,0] = 0
        return merge(v,fee,np.array(ix),np.array(h),
                     np.array([[2.,-1.,1.,0.],[-1.,-2.,-1.,-1.5]]),
                     np.array([[10,12,12],[20,22,22]]))

    def test_use_h_once(self):
        v,fee,calls = self.fixture([0,2],[-1,1])
        np.testing.assert_array_equal(v[0,5:],[-1,1,-1,0])
        np.testing.assert_array_equal(v[2,5:],-np.ones(4))
        np.testing.assert_array_equal(calls[0,5:],[2,2,2,4])
        self.assertEqual(fee[0,-1],24)

    def test_unaffected(self):
        v,fee,calls = self.fixture([0,2],[-1,1])
        self.assertTrue((v[[1,3],5:]==-1).all())
        self.assertTrue((fee[1,5:]==0).all())
        self.assertEqual(calls[3,-1],2)

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            self.fixture([0,2],[0,1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.fixture([2,2],[1,1])
