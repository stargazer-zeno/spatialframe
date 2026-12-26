"""Exercise the MQ19 comparison gate and image versus pair overlap.

Run python -B -m unittest discover -s tests -p 'test_mq19_score.py' -v.
The fixtures contain artificial model scores and counts only.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq19_score import shared, gate, ARMS


class ReportTests(unittest.TestCase):
    def test_missing_pair_can_hide_disjoint_errors(self):
        ix = np.arange(6).reshape(-1, 2)
        y = np.array([-1,1]*3)
        a = np.repeat(y[:,None], 2, axis=1)
        b = a.copy()
        a[[0,2]] *= -1
        b[[1,2]] *= -1
        result = shared(a,b,y,ix)
        self.assertEqual(result["four"]["neither"], 2)
        self.assertEqual(result["both_wrong_twice"], 1)
        self.assertEqual(result["pairs_with_common_miss"], 1)
        self.assertEqual(result["common_wrong_left"], 1)
        self.assertEqual(result["decisions_wrong_both"], 2)

    def test_controls_and_subgroup_harm_block_selection(self):
        results = {name: dict(groups=dict(all=dict(four=12 if name=="center" else 11,
                                                  dual_hits=60),
                                          hand=dict(four=4), limbs=dict(four=7)))
                   for name in ARMS}
        diff = dict(dual=dict(paired=dict(delta_pp=3, ci_pp=[.1, 4.])))
        self.assertTrue(all(gate(results,diff).values()))
        results["shuffle"]["groups"]["all"]["four"] = 12
        results["center"]["groups"]["hand"]["four"] = 3
        diff["dual"]["paired"]["ci_pp"][0] = 0
        self.assertEqual({k for k,v in gate(results,diff).items() if not v},
                         {"interval","above_controls","no_hand_loss"})
