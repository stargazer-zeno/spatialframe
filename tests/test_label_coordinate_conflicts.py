"""Unit-conflict hypotheses never accept labels or erase answer disagreement."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
spec=importlib.util.spec_from_file_location('conflicts',Path(__file__).resolve().parents[1]/'scripts/annotation/diagnose_label_coordinate_conflicts.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ConflictTests(unittest.TestCase):
    def run_case(self,opposite=False):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'items'/'q';p.mkdir(parents=True)
            a=dict(status='ok',semantic_answer='left',body_side='left',limb_region='not_applicable',owner_box=[10,10,90,90],target_box=[10,40,20,50],target_visibility='visible',head_box=None,anchor_points=[[20,50],[80,50]],anchor_kind='shoulders',visible_points=[])
            b=m.repair.label_pixels_to_normalized(dict(a,coordinate_space='pixel',image_size=[100,100]),100,100)
            if opposite:b.update(semantic_answer='right',body_side='right')
            (p/'annotation.json').write_text(json.dumps({'status':'unresolved'}))
            for phase,value in [('label',a),('verify',b)]:
                (p/(phase+'.json')).write_text(json.dumps({'status':'ok','value':value}))
            return m.diagnose(t,dict(id='q',category='human',width=100,height=100))
    def test_possible_units_never_accept(self):
        r=self.run_case();self.assertTrue(r['matches']);self.assertFalse(r['accepted']);self.assertFalse(r['evidence_verified'])
    def test_different_answers_not_reconciled_by_units(self):self.assertIsNone(self.run_case(True))

if __name__=='__main__':unittest.main()
