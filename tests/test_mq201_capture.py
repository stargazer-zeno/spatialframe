"""Synthetic crop and response tests for mq201_capture. Use unittest discovery."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq201_capture as c


class Crop(unittest.TestCase):
    def test_boxes(self):
        native,flip,tight = c.boxes([2,4,22,44],100)
        self.assertEqual(flip,[78,4,98,44])
        self.assertEqual(tight,[4,8,20,40])
        self.assertEqual(c.boxes(flip,100)[1],native)

    def test_bad(self):
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            c.boxes([2,0,2,3],8)

    def test_once(self):
        class Tool:
            def postprocess(self,outputs,center,scale):
                return None

        x,y = np.zeros((1,133,384)),np.zeros((1,133,512))
        x[0,13,45] = .3
        y[0,14,60] = .6

        def fake(tool,im,boxes):
            tool.postprocess((x,y),[10.,20.],[24.,32.])
            x.fill(0)
            return [[]]

        with patch.object(c,"pose_batch",fake):
            d = c.observe(Tool(),None,[0,0,20,40])
        self.assertEqual(d["rx"][0,45],.3)
        self.assertEqual(d["ry"][1,60],.6)
