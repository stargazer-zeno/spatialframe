"""Test MQ21 scoring and subgroup gates with synthetic results.

Usage: python -B -m unittest discover -s tests -p 'test_mq21_score.py' -v.
"""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq21_score import (Cluster, OBSERVE, TRANSFER, error_effect, extra_gate, stats, train_gate)


class Scoring(unittest.TestCase):
    def test_both_and_ties(self):
        v = np.array([[-1,-2],[1,0],[-2,3],[1,2]])
        sample = stats(v,np.array([-1,1,-1,1]))
        self.assertEqual(sample["both"],2)
        self.assertEqual(sample["correct"],[4,2])
        self.assertEqual(sample["ties"],1)
        self.assertEqual(sample["balanced"],[1,.5])

    def test_paired_loss_direction(self):
        cl = Cluster(np.array(["a","a","b"]))
        got = error_effect(cl,np.ones(3),np.zeros(3))
        self.assertEqual(got,dict(reduction=1.,ci=[1.,1.]))

    def test_extra_does_not_pass_on_mse_only(self):
        table = {k:dict(all=dict(both=10+int(k=="plus"))) for k in OBSERVE}
        diffs = {k:dict(error=dict(reduction=.02,ci=[.01,.03]),both=dict(delta_pp=3.2))
                 for k in ("calibrated","base")}
        self.assertTrue(all(extra_gate(table,diffs).values()))
        table["five_fit"]["all"]["both"]=11
        diffs["base"]["both"]["delta_pp"]=2.99
        self.assertEqual(extra_gate(table,diffs),dict(mse=True,gain=False,controls=False))

    def test_transfer_must_work_off_mask(self):
        reports = {k:dict(all=dict(both=40),hand=dict(both=20+int(k=="plus")),
                          uncovered=dict(both=11),four_hand=6) for k in TRANSFER}
        eff = dict(base=dict(both=dict(delta_pp=4,ci_pp=[.1,6])))
        self.assertTrue(all(train_gate(reports,eff).values()))
        reports["plus"]["uncovered"]["both"]=10
        reports["mismatch"]["hand"]["both"]=21
        eff["base"]["both"]["ci_pp"][0]=0
        self.assertEqual({k for k,v in train_gate(reports,eff).items() if not v},
                         {"controls","interval","uncovered"})
