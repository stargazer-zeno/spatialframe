"""Repair invariants: explicit coordinate units, hidden targets and schema-only fixes.

Run with unittest; synthetic geometry only, no API or model dependencies.
"""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('repair',Path(__file__).resolve().parents[1]/'scripts/annotation/repair_full_annotations.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RepairTests(unittest.TestCase):
    def geometry(self):return dict(status='ok',coordinate_space='pixel',image_size=[500,250],owner_box=[50,25,450,225],target_box=[100,100,150,150],target_visibility='visible',evidence_boxes=[],points=[[125,125]])
    def test_explicit_pixel_conversion(self):
        v=self.geometry();r=m.pixels_to_normalized(v,500,250)
        self.assertEqual(r['owner_box'],[100,100,900,900]);self.assertEqual(r['points'],[[250,500]])
        self.assertEqual(v['owner_box'],[50,25,450,225])
    def test_wrong_dimensions_rejected(self):
        with self.assertRaises(AssertionError):m.pixels_to_normalized(self.geometry(),250,500)
    def test_unstated_units_rejected(self):
        v=self.geometry();del v['coordinate_space']
        with self.assertRaises(KeyError):m.pixels_to_normalized(v,500,250)
    def test_hidden_target_never_invented(self):
        v=self.geometry();v.update(target_visibility='occluded',target_box=None,evidence_boxes=[[100,100,150,150]])
        self.assertIsNone(m.pixels_to_normalized(v,500,250)['target_box'])
        v['target_box']=[100,100,150,150]
        with self.assertRaises(AssertionError):m.pixels_to_normalized(v,500,250)
    def test_out_of_bounds_rejected(self):
        v=self.geometry();v['points']=[[501,100]]
        with self.assertRaises(AssertionError):m.pixels_to_normalized(v,500,250)
    def test_anchor_order_cannot_override_answer_disagreement(self):
        a=dict(status='ok',semantic_answer='left',body_side='left',limb_region='not_applicable',target_visibility='visible',owner_box=[0,0,1000,1000],target_box=[100,100,200,200],anchor_kind='hips',anchor_points=[[200,400],[800,400]])
        b=dict(a,anchor_points=list(reversed(a['anchor_points'])))
        self.assertTrue(m.pointset_compatible(a,b))
        b['semantic_answer']='right';b['body_side']='right'
        self.assertFalse(m.pointset_compatible(a,b))
    def test_label_pixels_preserve_identity_and_hidden_target(self):
        v=dict(status='ok',coordinate_space='pixel',image_size=[2000,1000],semantic_answer='right_hind',owner_box=[0,0,2000,1000],target_box=None,head_box=[100,100,300,200],anchor_points=[{'xy':[500,500]}],visible_points=[{'xy':[1000,500],'visibility':'visible'}])
        r=m.label_pixels_to_normalized(v,2000,1000)
        self.assertEqual(r['semantic_answer'],'right_hind');self.assertIsNone(r['target_box'])
        self.assertEqual(r['anchor_points'],[[250,500]])
        self.assertEqual(r['visible_points'][0]['xy'],[500,500])
        self.assertEqual(v['head_box'],[100,100,300,200])
    def test_schema_fix_preserves_answer_and_input(self):
        v=dict(semantic_answer='left',anchor_points=[{'xy':[12,34],'name':'hip'}])
        r,changes=m.normalize_label(v)
        self.assertEqual(r['anchor_points'],[[12,34]]);self.assertEqual(r['semantic_answer'],'left')
        self.assertIsInstance(v['anchor_points'][0],dict);self.assertTrue(changes)

if __name__=='__main__':unittest.main()
