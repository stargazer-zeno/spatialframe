"""Synthetic checks for visible support and the fixed-camera score comparator."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq8_vlm import tag
from mq17_data import design
from mq17_area import compact, corrected
from mq17_area_score import compare, margins


class Area(unittest.TestCase):
    def test_support_after_rings(self):
        pts=[[100,100],[400,300]]
        size=(640,480)
        r=dict(points=pts,masks=design(pts,size,'test')[0])
        black=Image.new('RGB',size)
        adj=corrected(r,black)
        for k in '01':
            x,y,d=r['masks']['hand'+k]
            real=black.copy()
            real.paste((128,128,128),(x,y,x+d,y+d))
            def area(im):
                return tag(im,pts,int(k)).getchannel('R').histogram()[128]
            self.assertEqual(area(real),area(adj['hand_ref'+k]))
            self.assertLess(area(real),d*d)

    def test_compact_area_and_bounds(self):
        self.assertEqual(compact(7,17).histogram()[255],17)
        self.assertEqual(compact(5,1).getbbox(),(2,2,3,3))
        with self.assertRaises(ValueError):
            compact(5,26)

    def test_repeated_conditions(self):
        keys=[[i,k,j] for i in range(184,260)
              for k in ('original','hand0','hand1','hand_ref0','hand_ref1') for j in range(2)]
        z=np.zeros((760,6))
        z[:,4:]=1
        before=margins(keys,z)
        z[6,4:]=-1
        r=compare(before,margins(keys,z))
        self.assertEqual(r['original']['changed'],0)
        self.assertEqual(r['actual']['changed'],0)
        self.assertEqual(r['updated']['changed'],1)
        keys[1]=keys[0]
        with self.assertRaises(ValueError):
            margins(keys,z)
