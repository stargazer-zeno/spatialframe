"""Exercise action credit and the lazy tool boundary with opposite reward preferences."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from native_request_bandit import dispatch, fit


class RequestBanditTest(unittest.TestCase):
    def test_opposite_rewards_reverse_actions_and_io(self):
        x = np.eye(2).repeat(20,axis=0)
        prior = np.array([False]*20+[True]*20)
        gains = np.where(prior,-1.,1.)
        w = fit(x,prior,gains,"RL")
        calls = []
        def tool():
            calls.append(1)
            return 2
        self.assertEqual(dispatch(w,x[0],False,0,tool)["answer"],2)
        self.assertEqual(dispatch(w,x[-1],True,0,tool)["answer"],0)
        self.assertEqual(calls,[1])

    def test_local_policy_credit_and_source_exclusion(self):
        from native_local_request_rl import neighbors, probabilities
        bank=np.ones((100,2))
        rank=neighbors(bank[:1],bank,["mine"],["mine"]+["other"]*99)
        self.assertNotIn(0,rank[0])
        gain=np.array([[-1.,-1.],[0.,0.],[1.,1.]])
        prior=np.array([True,True,False])
        for arm in ("RL","CE"):
            actual=probabilities(gain,prior,.02,arm)>.5
            np.testing.assert_array_equal(actual,[False,True,True])
