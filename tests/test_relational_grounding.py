"""Test public-only grounding, strict failures, crop geometry and probe controls.

Run unittest discovery. Synthetic pixels and question pairs exercise semantics,
provenance, malformed model JSON and unavailable control equality without GPU.
"""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from mirrorframe.relational_grounding import referent, grounding_history, parse_boxes, render
from mirrorframe.relational_tool_probe import history, sample_sources, CONDITIONS


class RelationalTests(unittest.TestCase):
    def setUp(self):
        self.stem='画面中戴派对帽穿深色球衣的人的支撑下巴的手'
        self.question=self.stem+'属于其自身的左侧还是右侧？'
        self.boxes=dict(subject_box=[200,100,800,900],target_box=[300,300,450,500])

    def test_preserves_relation_without_answer_question(self):
        self.assertEqual(referent(self.question),self.stem)
        self.assertEqual(referent(self.stem+'中心位于该人物双肩中点的画面左侧还是画面右侧？'),self.stem)
        h=grounding_history('/opaque/image.png',self.question)
        self.assertIn(self.stem,h[0]['content'][-1]['text'])
        self.assertNotIn('其自身的左侧还是右侧',h[0]['content'][-1]['text'])
        with self.assertRaises(ValueError):referent('arbitrary unrecognized input')

    def test_strict_geometry_rejects_malformed_and_extra_answers(self):
        invalid=['[]','```json\n{}\n```',json.dumps(dict(self.boxes,semantic_answer='left')),
                 '{"subject_box":null,"target_box":null,"target_box":null}',
                 '{"subject_box":[0,0,1000,1000],"target_box":[0,0,NaN,10]}']
        for target in ([1,2,0,4],[-1,0,3,4],[0,0,1001,9],[True,0,2,4],[0,0,2],None,[950,950,990,990]):
            invalid.append(json.dumps(dict(self.boxes,target_box=target)))
        for text in invalid:self.assertEqual(parse_boxes(text)['status'],'unavailable',text)
        self.assertEqual(parse_boxes(json.dumps(self.boxes))['status'],'ok')
        self.assertEqual(parse_boxes('{"subject_box":null,"target_box":null}')['reason'],'model_abstained')

    def test_render_automatic_only_and_no_fallback_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            im=Image.new('RGB',(200,100),'white')
            bad=parse_boxes('bad')
            self.assertEqual(render(im,bad,Path(tmp)/'bad')['views'],{})
            self.assertFalse((Path(tmp)/'bad').exists())
            with self.assertRaises(ValueError):render(im,dict(parse_boxes(json.dumps(self.boxes)),is_gold=True),tmp)
            output=render(im,parse_boxes(json.dumps(self.boxes)),Path(tmp)/'valid')
            self.assertEqual(output['crop_box'],[22,0,178,100])
            for view in output['views'].values():
                with Image.open(view['path']) as p:self.assertEqual(p.size,(512,512))
            self.assertNotEqual(output['views']['BOX']['sha256'],output['views']['O']['sha256'])
            self.assertNotEqual(output['views']['CROP']['sha256'],output['views']['O']['sha256'])

    def test_deterministic_pixels_and_crop_preserves_image_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            im=Image.new('RGB',(200,100),'blue');im.paste('red',(0,0,100,100))
            a=render(im,parse_boxes(json.dumps(self.boxes)),Path(tmp)/'a')
            b=render(im,parse_boxes(json.dumps(self.boxes)),Path(tmp)/'b')
            for k in a['views']:self.assertEqual(a['views'][k]['sha256'],b['views'][k]['sha256'])
            with Image.open(a['views']['CROP']['path']) as crop:
                self.assertGreater(crop.getpixel((100,256))[0],200)
                self.assertGreater(crop.getpixel((412,256))[2],200)

    def test_no_gold_fields_or_paths_in_text(self):
        row=dict(image='/opaque.png',question=self.question)
        poison=dict(row,gold='POISON',question_id='POISON',paired_answer='POISON')
        for arm in CONDITIONS:
            a=history(row,arm,'/view.png' if arm not in ('D','OLD_D') else None,'ok')
            self.assertEqual(a,history(poison,arm,'/view.png' if arm not in ('D','OLD_D') else None,'ok'))
            self.assertNotIn('/opaque.png',a[0]['content'][-1]['text'])

    def test_visual_controls_only_change_second_image(self):
        row=dict(image='/a.png',question=self.question)
        t=history(row,'BOX','/box.png','ok');o=history(row,'O','/orig.png','ok')
        o[0]['content'][1]['image']='/box.png'
        self.assertEqual(t,o)
        for arm in ('BOX','CROP','V3'):
            self.assertEqual(history(row,arm,None,'unavailable'),history(row,'O',None,'unavailable'))
        with self.assertRaises(ValueError):history(row,'CROP','/fake.png','unavailable')
        with self.assertRaises(ValueError):history(row,'BOX',None,'ok')

    def test_stratified_selection_excludes_sources_and_eval(self):
        rows=[];labels={}
        for part in ('upper','lower'):
            for side in ('left','right'):
                for i in range(5):
                    key=f'{part}-{side}-{i}'
                    for frame in ('body','screen'):
                        q=key+frame
                        rows.append(dict(question_id=q,source_group=key,part=part,frame=frame,
                            split='old_dev' if i==4 else 'new_train',question=self.question))
                        labels[q]=dict(semantic_answer=side)
        excluded={'upper-left-0'}
        a=sample_sources(rows,labels,excluded,2,7,'validation')
        self.assertEqual(a,sample_sources(rows,labels,excluded,2,7,'validation'))
        self.assertEqual(len(a),16)
        self.assertFalse(excluded & {r['source_group'] for r in a})
        self.assertTrue(all(r['split']=='new_train' for r in a))

    def test_real_peft_disable_context_restores_adapter(self):
        import torch
        from peft import get_peft_model, LoraConfig
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.linear=torch.nn.Linear(2,2,bias=False)
            def forward(self,x):return self.linear(x)
        model=get_peft_model(Tiny(),LoraConfig(r=1,lora_alpha=1,target_modules=['linear']))
        for n,p in model.named_parameters():
            if 'lora_' in n:torch.nn.init.constant_(p,1.)
        x=torch.ones(1,2);before=model(x).detach().clone()
        with model.disable_adapter():
            disabled=[m.disable_adapters for m in model.modules() if hasattr(m,'disable_adapters') and not callable(m.disable_adapters)]
            self.assertTrue(disabled and all(disabled))
            self.assertFalse(torch.allclose(before,model(x)))
        self.assertTrue(torch.allclose(before,model(x)))
        self.assertFalse(any(m.disable_adapters for m in model.modules() if hasattr(m,'disable_adapters') and not callable(m.disable_adapters)))

    def test_candidate_gate_requires_information_beyond_duplicate_image(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts/audit_relational_tool_probe.py'
        spec=importlib.util.spec_from_file_location('ground_audit',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        items=[dict(question_id=str(i)) for i in range(10)]
        labels={str(i):dict(semantic_answer='left' if i%2 else 'right') for i in range(10)}
        cells={arm:{} for arm in ('D','O','BOX','CROP')}
        for i in range(10):
            q=str(i);gold=labels[q]['semantic_answer'];other='right' if gold=='left' else 'left'
            for arm in cells:
                pred=other if (arm=='D' and i<8) or (arm=='O' and i<4) else gold
                cells[arm][q]=dict(tool_status='ok',raw=dict(text=json.dumps(dict(action='answer',semantic_answer=pred))))
        self.assertTrue(module.candidate_gate(items,cells,labels)['BOX']['passed'])
        cells['O']=cells['BOX']
        self.assertFalse(module.candidate_gate(items,cells,labels)['BOX']['passed'])

    def test_unavailable_and_single_side_are_not_valid_visual_opportunities(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts/audit_relational_tool_probe.py'
        spec=importlib.util.spec_from_file_location('ground_gate',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        items=[dict(question_id=str(i)) for i in range(10)]
        labels={str(i):dict(semantic_answer='left') for i in range(10)}
        def rows(pred,status):return {str(i):dict(tool_status=status,raw=dict(text=json.dumps(dict(action='answer',semantic_answer=pred)))) for i in range(10)}
        cells=dict(D=rows('right','ok'),O=rows('right','ok'),BOX=rows('left','ok'),CROP=rows('left','unavailable'))
        result=module.candidate_gate(items,cells,labels)
        self.assertFalse(result['BOX']['requirements']['both_gold_sides'])
        self.assertEqual(result['CROP']['correction_ids'],[])
