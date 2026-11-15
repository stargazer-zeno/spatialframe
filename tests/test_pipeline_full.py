"""Test native animal labels, blind API boundaries and durable recovery.

Run unittest discovery. Uses mock HTTP only; never spends API credits.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from mirrorframe import pipeline_full as m


def label():
    return dict(status='ok',question='Which foot?',semantic_answer='left',owner_description='男子',target_description='抬起的脚',owner_box=[10,10,950,950],target_box=[100,600,200,800],target_visibility='visible',body_side='left',limb_region='not_applicable',head_direction='uncertain',near_far='unknown',anchor_kind='hips',anchor_points=[[400,500],[600,500]],visible_points=[],head_box=None,reason='visible attachment')


class FullTests(unittest.TestCase):
    def test_native_option_synonyms(self):
        for s in ['C. Left hind','C. Left posterior','C. Left rear','C. Left back','C. Left hind leg']:
            self.assertEqual(m.norm_answer(s),'left_hind')
        self.assertEqual(m.norm_answer('B.Right'),'right')

    def test_no_labels_or_ids_in_public_packet(self):
        r=dict(image='x',image_sha256='h',question='q',options=['A. Left'],category='animal',answer='secret',id='secretfilename',body_identity='left')
        self.assertEqual(set(m.public_packet(r)),{'image','image_sha256','question','options','category'})

    def test_hidden_target_geometry_rejected(self):
        v=label();v['target_visibility']='absent'
        with self.assertRaises(AssertionError):m.validate_label(v,dict(category='human',question=v['question']))
        v['target_box']=None;m.validate_label(v,dict(category='human',question=v['question']))
        t=dict(status='ok',owner_box=[0,0,100,100],target_box=[0,0,20,20],target_visibility='absent',points=[],evidence_boxes=[])
        with self.assertRaises(AssertionError):m.validate_tool(t)
        t.update(target_box=None,evidence_boxes=[[0,0,20,20]]);m.validate_tool(t)

    def test_native_four_class_is_not_binary_pair(self):
        r=dict(id='x',component='x',image='i',image_sha256='h',split='train',category='animal',question='Which leg?',options=['A. Left front','B. Right front','C. Left hind','D. Right hind'])
        v=label();v.update(question=r['question'],semantic_answer='right_hind',body_side='right',limb_region='hind',anchor_kind='not_applicable',anchor_points=[])
        m.validate_label(v,r);p=m.make_pairs(r,dict(status='provisional',label=v,question=r['question']))
        self.assertEqual(len(p),1);self.assertEqual(p[0]['semantic_answer'],'right_hind');self.assertEqual(p[0]['question'],r['question'])

    def test_no_pair_when_reference_or_visible_target_missing(self):
        r=dict(id='x',component='x',image='i',image_sha256='h',split='train',category='human')
        a=dict(status='provisional',label=label(),question='Which foot?')
        self.assertEqual(len(m.make_pairs(r,a)),2)
        a['label']['anchor_points']=[];self.assertEqual(m.make_pairs(r,a),[])

    def test_disagreement_is_not_agreement(self):
        a=label();b=copy.deepcopy(a);b['body_side']='right';b['semantic_answer']='right';self.assertFalse(m.compatible(a,b))
        b=copy.deepcopy(a);b['target_box']=[700,700,800,900];self.assertFalse(m.compatible(a,b))
        self.assertTrue(m.compatible(a,copy.deepcopy(a)))

    def test_retry_resume_and_no_key_in_output(self):
        class Response:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'ok':True})))],usage={'total_tokens':10})).encode()
        with tempfile.TemporaryDirectory() as d:
            im=Path(d)/'image.png';Image.new('RGB',(10,10)).save(im)
            p=dict(image=str(im),question='q',options=[],category='animal')
            api=m.Api(dict(VLM_MODEL='test',VLM_BASE_URL='https://example.invalid',VLM_API_KEY='secret-key-test'),d)
            with patch('urllib.request.urlopen',side_effect=[TimeoutError('timeout'),Response()]) as http,patch('time.sleep'):
                a=api.call('id','test',p,'prompt');self.assertEqual(http.call_count,2)
                self.assertEqual(api.call('id','test',p,'prompt'),a);self.assertEqual(http.call_count,2)
                # Result was interrupted after the successful raw attempt: no new HTTP.
                (Path(d)/'items/id/test.json').unlink();self.assertEqual(api.call('id','test',p,'prompt')['status'],'ok');self.assertEqual(http.call_count,2)
            self.assertNotIn('secret-key-test',str(list((Path(d)/'items').rglob('*.json'))))
            with self.assertRaises(AssertionError):api.call('id','test',p,'changed prompt')

    def test_retry_budget_and_circuit(self):
        import urllib.error
        with tempfile.TemporaryDirectory() as d:
            im=Path(d)/'i.png';Image.new('RGB',(2,2)).save(im);p=dict(image=str(im),question='q',options=[],category='animal')
            api=m.Api(dict(VLM_MODEL='x',VLM_BASE_URL='https://example.invalid',VLM_API_KEY='key'),d)
            with patch('urllib.request.urlopen',side_effect=TimeoutError()),patch('time.sleep'):
                r=api.call('x','stage',p,'p');self.assertEqual(r['status'],'error')
                self.assertEqual(len(list((Path(d)/'items/x/stage_attempts').glob('*.json'))),3)
            api2=m.Api(api.config,Path(d)/'second')
            with patch('urllib.request.urlopen',side_effect=urllib.error.HTTPError('x',401,'bad',None,None)):
                with self.assertRaises(RuntimeError):api2.call('x','stage',p,'p')
                self.assertTrue(api2.stop.is_set())

    def test_exclusive_writer_and_atomic_file(self):
        with tempfile.TemporaryDirectory() as d:
            with m.exclusive(d):
                with self.assertRaises(RuntimeError):
                    with m.exclusive(d):pass
            p=Path(d)/'r.json';p.write_text('{partial');m.atom(p,{'done':1});self.assertEqual(json.loads(p.read_text()),{'done':1})
