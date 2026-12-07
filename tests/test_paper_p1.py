"""Check cyclic readout, invalid geometry, and paired scoring in paper P1."""
from pathlib import Path
import sys
import unittest
import json

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p1_ablate import aligned
from paper_p1_point_format import matched
from paper_p1_local_tools import packet,valid,padded
from paper_p1_metrics import summarize,SEEDS,exact_option_slot


class PaperP1Tests(unittest.TestCase):
    def test_cyclic_readout_uses_all_physical_rows(self):
        # Shift zero supports A. Other real forwards support original option C.
        scores=[[9,0,0,0],[0,9,0,0],[9,0,0,0],[0,0,0,9]]
        self.assertEqual([aligned(scores,s).pred for s in range(4)],[2,1,0,3])
        self.assertNotEqual(np.argmax(scores[0]),aligned(scores,0).pred)

    def test_genuine_option_echo_respects_displayed_rotation(self):
        opts=['A. Left','B. Right']
        rec=dict(slot=-1,order=[1,0],text='A. Right')
        self.assertEqual(exact_option_slot(rec,opts),0)
        self.assertEqual(exact_option_slot(dict(rec,text='A. Left'),opts),-1)
        self.assertEqual(exact_option_slot(dict(rec,text='maybe A. Right'),opts),-1)

    def test_labeled_points_require_one_visible_hit_and_distinct_anatomy(self):
        trace=dict(available=True,calls=[dict(output='{"target":[0,0,100,100]}'),{}])
        def match(points):
            trace['calls'][1]['output']=json.dumps(points)
            return matched(trace)
        target=dict(label='right_front',point_2d=[10,20])
        self.assertEqual(match([target,dict(label='left_front',point_2d=[400,300])]),'right_front')
        self.assertIsNone(match([target,dict(label='left_front',point_2d=[30,30])]))
        self.assertIsNone(match([target,target]))
        self.assertIsNone(match([dict(label='right_front',point_2d=[-1,4])]))

    def test_geometry_failures_and_crop(self):
        self.assertIsNone(packet('unknown'))
        self.assertEqual(packet('```json\n{"x":1}\n```'),{'x':1})
        for bad in ([0,0,1001,10],[0,20,10,0],[0,0,float('nan'),1],[False,0,2,2]):
            self.assertFalse(valid(bad,4))
        self.assertEqual(padded([10,10,90,90],[0,5,15,15],100,100),[0,0,100,100])

    def test_paired_circular_transition_with_shared_sources(self):
        rows=[]
        for seed in SEEDS:
            for i in range(3):
                for arm in ('Init','B'):
                    score=int(i==0) if arm=='Init' else int(i!=0)
                    rows.append(dict(seed=seed,id=str(i),arm=arm,source_group=str(i//2),family='human2',
                                     vanilla=score,circular=score,calls=0,invalid=0,original_invalid=0,api_prompt_tokens=0,
                                     api_completion_tokens=0,api_refusals=0,receipt_seconds=None))
        d=summarize(rows)['paired']['B minus Init']['circular']
        self.assertEqual(d['wrong_to_right'],[2]*3)
        self.assertEqual(d['right_to_wrong'],[1]*3)
        self.assertAlmostEqual(d['delta']['mean'],1/3)
