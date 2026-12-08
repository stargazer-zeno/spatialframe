"""Exercise binary advantage optimization, isolation of public features and replay.

Run with unittest discovery. Inputs are synthetic and require no frozen assets.
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p3a_policy import action,utilities,matrix
from paper_p3a_recount import decisions,replay_advantages


class RoutingTest(unittest.TestCase):
    def test_ce_and_expected_advantage_differ(self):
        idx=np.arange(4).reshape(1,4)
        u=utilities(idx,np.ones_like(idx),np.array([1,1,-1,0]),4)
        np.testing.assert_array_equal(u,[[.25,.5,.75]])
        pts=[dict(method=m,threshold=.1) for m in ('RL','CE')]
        self.assertEqual(decisions(pts,u[0],[0]*4),[True,False])
        self.assertEqual([bool(action(p,u,np.zeros((1,4)))[0]) for p in pts],[True,False])

    def test_cost_monotonic_and_limits(self):
        u=np.array([[-.1,.1,.8],[.4,.7,.9]])
        choices=[action(dict(method='RL',threshold=t),u,np.zeros((2,4))) for t in [-1.01,0,.5,1.01]]
        self.assertEqual([int(v.sum()) for v in choices],[2,1,0,0])

    def test_public_features_independent_of_option_letters(self):
        q='Which hand is visible?';raw=[.3,.7,.8,.1]
        a=matrix([(q,['A. Left','B. Right'],raw),(q,['A. Right','B. Left'],raw)],{'hand':1.})
        np.testing.assert_allclose(a[0],a[1])


    def test_independent_recount_of_tied_neighbors(self):
        opts=['A. Left','B. Right']
        query=('Which hand?',opts,[.4,.4,1.,0.])
        replay=replay_advantages([query]*3,[query],np.array([1,-1,0]),2)
        np.testing.assert_allclose(replay,[[0,.5,.5]])
