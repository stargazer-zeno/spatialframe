"""Check tool-readout decisions respect skipped requests and conflicting observations."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from native_tool_readout_policy import decisions, policy_answers


class ToolReadoutTests(unittest.TestCase):
    def test_post_only_routes_observed_disagreements(self):
        rows=[dict(call=call,available=available,standard=0,marked=marked,old=0,group="dev")
              for call,available,marked in ((False,True,1),(True,False,0),(True,True,0),(True,True,1))]
        bank=np.ones((100,1))
        for gain,expected in ((1,[0,0,0,1]),(-1,[0,0,0,0])):
            result=list(decisions("post",np.ones((4,1)),rows,bank,np.array(["train"]*100),
                                  np.full(100,gain),[("RL",12,.03),("CE",12,.03)]))
            for arm,k,beta,use in result:
                np.testing.assert_array_equal(use,expected)
                np.testing.assert_array_equal(policy_answers(rows,use),expected)

    def test_pooled_estimate_excludes_all_models_of_same_source(self):
        from native_pooled_request import estimate, table, switch
        rows=[dict(g=g,keys=[("eye",)],group=group) for group,g in (("self",-1),("other",1)) for _ in range(3)]
        p,n=estimate(rows[:1],table(rows),3)
        np.testing.assert_allclose(p,[.25]);np.testing.assert_allclose(n,[0.])
        self.assertTrue(switch(p,n,.12,"RL")[0])
