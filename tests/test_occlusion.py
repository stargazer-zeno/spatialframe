"""Test mask geometry and pixel isolation; run with unittest discovery.

Synthetic inputs test interventions only; no experiment labels are generated.
"""
import unittest
from PIL import Image
from mirrorframe.occlusion import integer_box, background_box, intersects, render


class OcclusionTests(unittest.TestCase):
    def test_rounding_and_invalid_geometry(self):
        self.assertEqual(integer_box([1.2,2.1,4.8,6.2],(10,10)),[1,2,5,7])
        for box in ([-.1,0,3,4],[0,0,10.1,4],[3,0,3,4],[0,float('nan'),4,4]):
            with self.assertRaises(ValueError):integer_box(box,(10,10))

    def test_exhaustive_availability_matches_bruteforce(self):
        size=(7,6)
        for w in range(1,7):
            for h in range(1,6):
                target=[0,0,w,h];owner=[1,1,5,5]
                valid=[[x,y,x+w,y+h] for y in range(7-h) for x in range(8-w)
                       if not intersects([x,y,x+w,y+h],target) and not intersects([x,y,x+w,y+h],owner)]
                chosen=background_box(size,target,owner,'fixed')
                self.assertEqual(chosen is None,not valid)
                if valid:self.assertIn(chosen,valid)
                self.assertEqual(chosen,background_box(size,target,owner,'fixed'))

    def test_mask_is_half_open_and_preserves_other_pixels(self):
        source=Image.new('RGB',(8,7),(10,20,30));box=[2,1,5,6];masked=render(source,box)
        for y in range(7):
            for x in range(8):
                self.assertEqual(masked.getpixel((x,y)),(128,128,128) if 2<=x<5 and 1<=y<6 else (10,20,30))
        self.assertEqual(source.getpixel((3,3)),(10,20,30))

    def test_no_background_is_not_a_fabricated_crop(self):
        self.assertIsNone(background_box((10,10),[1,1,3,3],[0,0,10,10],'x'))
