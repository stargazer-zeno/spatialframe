"""Algebra and overdraw regression tests for MQ17 post-processing controls."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq17_controls import shift, coverage
from mq17_data import design


class Supplemental(unittest.TestCase):
    def test_proxy_cancels_label_but_magnitude_does_not(self):
        z=np.zeros(2)
        values=[dict(original=z,hand0=z-2,hand_ref0=z,hand1=z-1,hand_ref1=z)]*2
        args=(np.array([1,-1]),np.array(['p','q']),np.array([1,0]),np.array([-1,-1]))
        result=shift(values,args,np.arange(2),'hand')
        self.assertEqual(result['tool_only']['mean'],-1)
        self.assertEqual(result['abs_proxy']['mean'],0)
        self.assertEqual(result['abs_left']['mean'],1)
        self.assertEqual(result['abs_right']['mean'],-1)
        self.assertIsNone(result['abs_assisted'])

    def test_overdraw(self):
        points=[[200,300],[800,300]]
        masks=design(points,(1280,720),'unit')[0]
        rows=[dict(group=g,points=points,masks=masks) for g in ('mirror','fixed','pilot')]
        sizes=coverage(rows)
        self.assertEqual(sizes['mirror']['mean_area'],[1.,1.])
        self.assertLess(sizes['pilot']['mean_area'][0],sizes['pilot']['mean_area'][1])
