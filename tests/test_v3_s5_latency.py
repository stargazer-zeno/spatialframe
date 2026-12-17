"""Exercise the S5 trial controller and recount offline with a deterministic CPU clock.

Run unittest discovery with src:scripts on PYTHONPATH. No models, labels or GPU.
"""
import itertools
import unittest
from unittest.mock import Mock

import numpy as np

from v3_s5_latency_probe import ARMS, Clock, trial
from v3_s5_recount import independent_check, paired_ci, read_trials, summarize


class S5Latency(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='public', frame='F_BODY', source_group='scene', options=['left','right'])
        self.runtime = Mock()
        self.runtime.direct.return_value = ([[.8,.2],[.9,.1]],0)
        self.runtime.det.return_value = 1
        self.runtime.route.return_value = (2, None, 0)
        self.runtime.exit_slot.return_value = 0
        self.runtime.answer3.return_value = 0
        self.runtime.answer2.return_value = 0

    def execute(self, arm):
        clock = Clock(lambda:None,itertools.count(step=1000000).__next__)
        return trial(self.runtime,self.row,arm,clock)

    def test_fresh_reads_and_physical_exit(self):
        records = [self.execute(a) for a in ARMS]
        self.assertEqual(self.runtime.rgb.call_count,5)
        self.assertEqual(self.runtime.dual.call_count,1)
        self.assertEqual(self.runtime.observe3.call_count,4)
        self.assertEqual(self.runtime.exit_slot.call_count,2)
        self.assertEqual(records[-1]['t_post_vlm_ms'],0)
        self.assertTrue(records[-1]['early_exit'])
        self.assertEqual(records[2]['t_post_vlm_ms'],1)
        self.assertEqual(records[2]['t_total_ms'],8)
        self.assertEqual(read_trials([self.row],records),records)
        records[-1]['t_total_ms'] += .01
        with self.assertRaisesRegex(ValueError,'sum'):
            read_trials([self.row],records)

    def test_zero_and_two_dimensional_paths(self):
        for a in (0,1):
            self.runtime.route.return_value = a,None,0
            rec = self.execute(ARMS[4])
            self.assertFalse(rec['early_exit'])
            self.assertEqual(rec['t_2d_ms'],a)
        self.runtime.dual.assert_not_called()
        self.runtime.observe3.assert_not_called()
        self.runtime.render.assert_not_called()
        self.runtime.answer2.assert_called_once()

    def test_quantiles_and_cluster_pairing(self):
        rows = [dict(self.row,id=str(i),source_group='a' if i<2 else 'b') for i in range(3)]
        trials = []
        for i,row in enumerate(rows):
            for j in range(5):
                self.row = row
                rec = self.execute(ARMS[(i+j)%5])
                if rec['arm']==ARMS[0]:
                    rec.update(t_total_ms=(1,3,11)[i],t_pre_vlm_ms=(1,3,11)[i])
                trials.append(rec)
        metrics = summarize(read_trials(rows,trials),rows)
        independent_check(trials,metrics)
        direct = metrics['all'][ARMS[0]]
        self.assertEqual(direct['mean_ms'],5)
        self.assertEqual(direct['p50_ms'],3)
        self.assertAlmostEqual(direct['p95_ms'],10.2)
        np.testing.assert_allclose(paired_ci([0,2,12],['a','a','b']),[1,12])
        diff = direct['compared_to'][ARMS[1]]
        self.assertEqual(diff['difference_ci95_ms'],[-2,7])
        self.assertEqual(diff['speedup'],.8)

    def test_reject_short_or_reordered_trace(self):
        records = [self.execute(a) for a in ARMS]
        for invalid in (records[:-1],records[::-1]):
            with self.assertRaises(ValueError):
                read_trials([self.row],invalid)
