"""Adversarial controls for train-only interface repair selection and histories.

Run unittest discovery. Synthetic public inputs test label exclusion, exact
unavailable reuse, matched visual histories, and source-level selection.
"""
import json
import unittest
from mirrorframe.tool_interface_repair import history, choose_validation, CONDITIONS, CLEAN

class RepairTests(unittest.TestCase):
    def setUp(self):
        self.item=dict(image='/public/original.png',question='目标的身体左侧还是右侧？')
        self.tool=dict(status='ok',view_path='/public/real.png')
    def test_public_inputs_only(self):
        altered=dict(self.item,gold='right',semantic_answer='left',pair_answer='poison',question_id='poison')
        for c in CONDITIONS:
            self.assertEqual(history(self.item,self.tool,c,'/public/control.png'),history(altered,self.tool,c,'/public/control.png'))
        self.assertNotIn('"semantic_answer":"left"',CLEAN)
    def test_unavailable_same_input_no_extra_image(self):
        for family in ('CLEAN','GROUND'):
            t=history(self.item,dict(status='unavailable'),family+'_T')
            self.assertEqual(t,history(self.item,dict(status='unavailable'),family+'_O'))
            self.assertEqual(sum(p['type']=='image' for h in t if isinstance(h['content'],list) for p in h['content']),1)
    def test_only_second_image_changes_in_control(self):
        for family in ('CLEAN','GROUND'):
            t=history(self.item,self.tool,family+'_T')
            o=history(self.item,self.tool,family+'_O','/public/control.png')
            o[-1]['content'][0]['image']=self.tool['view_path']
            self.assertEqual(t,o)
            self.assertEqual(t[0]['content'][-1]['text'].replace('当前问题：','本次固定直接回答，禁止调用工具。\n当前问题：'),history(self.item,self.tool,family+'_D')[0]['content'][-1]['text'])
    def test_missing_or_invalid_observation_rejected(self):
        with self.assertRaises(ValueError):history(self.item,self.tool,'CLEAN_O')
        with self.assertRaises(ValueError):history(self.item,dict(status='pretend'),'GROUND_T')
        with self.assertRaises(ValueError):history(self.item,self.tool,'UNKNOWN')
    def test_selection_is_disjoint_and_deterministic(self):
        rows=[];labels={}
        for part in ('upper','lower'):
            for side in ('left','right'):
                for n in range(18):
                    group=f'{part}-{side}-{n}'
                    for frame in ('body','screen'):
                        q=group+'-'+frame;rows.append(dict(source_group=group,question_id=q,frame=frame,part=part,split='new_train'))
                        labels[q]=dict(semantic_answer=side)
        excluded={'upper-left-0'}
        selected,_=choose_validation(rows,labels,excluded)
        self.assertEqual(selected,choose_validation(rows,labels,excluded)[0])
        self.assertEqual(len(selected),128)
        self.assertFalse({r['source_group'] for r in selected}&excluded)
        for r in rows:r['split']='old_dev'
        with self.assertRaises(ValueError):choose_validation(rows,labels,excluded)

class IndependentScoreTests(unittest.TestCase):
    def test_strict_invalid_outputs(self):
        from importlib.util import spec_from_file_location, module_from_spec
        from pathlib import Path
        spec=spec_from_file_location('repair_audit',Path(__file__).resolve().parents[1]/'scripts/audit_tool_interface_repair.py')
        module=module_from_spec(spec);spec.loader.exec_module(module)
        for text in ['[]','{"action":"answer","semantic_answer":"left","semantic_answer":"right"}','{"action":"locate"}','{"action":"answer","semantic_answer":"left","extra":1}']:
            self.assertIsNone(module.strict_side(text))
        self.assertEqual(module.strict_side('{"action":"answer","semantic_answer":"right"}'),'right')
    def test_independent_pair_bootstrap_preserves_sources(self):
        from importlib.util import spec_from_file_location, module_from_spec
        from pathlib import Path
        from mirrorframe.tool_response_bias_report import bootstrap
        spec=spec_from_file_location('repair_audit2',Path(__file__).resolve().parents[1]/'scripts/audit_tool_interface_repair.py')
        module=module_from_spec(spec);spec.loader.exec_module(module)
        items=[dict(question_id=str(i),source_group=str(i//2)) for i in range(6)]
        labels={str(i):dict(semantic_answer='left') for i in range(6)}
        def rows(preds):return {str(i):dict(raw=dict(text=json.dumps(dict(action='answer',semantic_answer=p)))) for i,p in enumerate(preds)}
        a=rows(['left','left','left','right','right','right']);b=rows(['left','right','left','left','right','left'])
        reference=bootstrap(items,a,b,labels);independent=module.independent_delta(items,a,b,labels)
        self.assertTrue(all(reference[k]==v for k,v in independent.items()))
