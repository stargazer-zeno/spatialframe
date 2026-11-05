"""Unit checks for box-only observation eligibility and non-invented rendering.

Run with unittest discovery; inputs are synthetic automatic boxes, outputs are
eligibility and deterministic pixels. Real input/token audits are separate.
"""
import copy
import unittest
from PIL import Image
from mirrorframe.box_observation_probe import geometry,render


class BoxObservationTests(unittest.TestCase):
    def tool(self):
        return dict(is_gold=False,status='ok',query_trace=dict(status='ok'),selected_owner=dict(box=[10,10,90,90],score=.8),selected_target=dict(box=[20,20,30,30],score=.7))

    def test_anchor_failure_only(self):
        t=self.tool();expected=geometry(t,(100,100));self.assertEqual(expected['status'],'ok')
        t.update(status='unavailable',error='ValueError: missing or low-confidence anchor')
        self.assertEqual(geometry(t,(100,100)),expected)
        t['error']='RuntimeError: detection failed';self.assertEqual(geometry(t,(100,100))['status'],'unavailable')

    def test_invalid_geometry_and_provenance(self):
        for key,value in [('is_gold',True),('query_trace',dict(status='unavailable')),('selected_target',dict(box=[20,20,float('nan'),30],score=.7)),('selected_target',dict(box=[99,99,100,100],score=.7)),('selected_owner',dict(box=[-1,0,90,90],score=.8)),('selected_owner',dict(box=[10,10,90,90],score=.1))]:
            t=self.tool();t[key]=value;self.assertEqual(geometry(t,(100,100))['status'],'unavailable')

    def test_actual_pixels_and_immutable_input(self):
        t=self.tool();old=copy.deepcopy(t);im=Image.new('RGB',(100,100),'white');obs=geometry(t,im.size)
        a=render(im,obs,True);b=render(im,obs,False)
        self.assertEqual(a.size,b.size);self.assertNotEqual(a.tobytes(),b.tobytes());self.assertEqual(t,old);self.assertEqual(im.getpixel((20,20)),(255,255,255))
        with self.assertRaises(ValueError):render(im,dict(status='unavailable'),True)
