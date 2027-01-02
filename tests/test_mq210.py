"""MQ210 synthetic replay and contrast tests. Run via unittest discovery."""
import unittest
import numpy as np
from mq181_stats import replay
from mq210_check import restore
from mq210_score import partitions, stratum, grouped


class Scoring(unittest.TestCase):
    def setUp(self):
        self.a = np.ones((5,8),int)
        self.a[[0,1],0] = -1
        self.a[3,5] = 0
        self.votes = np.array([[1,-1,1],[-1,1,1],[1,0,1],[1,0,-1],[1,1,1]])
        self.correct = np.array([-1,1,1,1,1])[:,None,None]
        self.answers = np.concatenate((restore(self.votes,np.arange(5),self.a),
                                       self.votes[:,None]),axis=1)
        self.g = np.array([1,1,2,2,3])

    def test_induced_answer(self):
        prev = self.votes[:,None]
        hits = replay(prev,prev==self.correct,self.answers)
        np.testing.assert_array_equal(hits,self.answers==self.correct)

    def test_gain_loss(self):
        z = stratum(self.answers==self.correct,self.a,self.answers,self.g)
        item = z["contrasts"]["DB-B"]
        self.assertEqual(item["gain"],[1]*3)
        self.assertEqual(item["loss"],[1]*3)
        self.assertEqual(item["changed"],[2]*3)
        self.assertEqual(z["methods"]["GC"]["unanswered"],[0,1,0])
        self.assertEqual(z["methods"]["GC"]["direct"],4)

    def test_partitions(self):
        m = dict(partitions(self.a))
        self.assertEqual(m["D_differ"].tolist(),[0,1])
        self.assertNotIn(3,m["G_agree"])
        self.assertNotIn(3,m["G_differ"])
        self.assertEqual(len(m["old_agree"]),5)

    def test_opposite_within_group(self):
        out = grouped(np.array([1,-1,0,0,0]),self.g)
        self.assertEqual(out["active"],0)
        self.assertEqual(out["p"],1.)
        self.assertEqual(out["interval_pp"],[0.,0.])

    def test_single_active_group(self):
        out = grouped(np.array([0,0,-1,0,0]),self.g)
        self.assertEqual(out["total"],-1)
        self.assertEqual(out["p"],1.)
        self.assertEqual(out["pp"],-20.)

    def test_untouched_rows(self):
        ans = restore(self.votes,np.array([4,2]),self.a[:2])
        self.assertTrue((ans[[0,1,3]]==self.votes[[0,1,3],None]).all())
        self.assertTrue((ans[[4,2],0]==-1).all())
