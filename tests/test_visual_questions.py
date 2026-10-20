"""Synthetic formal-question identity and isolation checks, run by unittest."""
import unittest
from mirrorframe.visual_questions import runtime_input, question_key, execution_key, validate


class FormalQuestionTests(unittest.TestCase):
    def row(self, frame='body'):
        question = ('男孩的握着勺子的手属于其自身的左侧还是右侧？' if frame == 'body' else
                    '男孩的握着勺子的手中心位于该人物双肩中点的画面左侧还是画面右侧？')
        r = dict(question_id='p_'+frame, pair_id='p', source_group='s', image='i.png',
                 image_sha256='pixels', question=question, frame=frame, split='new_train',
                 part='upper', accepted=False)
        r['question_version'] = question_key(r)
        return r

    def test_runtime_whitelist_excludes_added_gold(self):
        r = dict(self.row(), semantic_answer='left', body_identity='left',
                 owner_box=[1,2,3,4], paired_answer='right')
        self.assertEqual(set(runtime_input(r)), {'image','question'})
        self.assertEqual(runtime_input(r)['question'], r['question'])

    def test_shared_execution_requires_full_query_and_backend_identity(self):
        body, screen = self.row(), self.row('screen')
        self.assertNotEqual(question_key(body), question_key(screen))
        self.assertEqual(execution_key(body,{}), execution_key(screen,{}))
        self.assertNotEqual(execution_key(body,{}), execution_key(body,{'threshold':0.9}))
        revised = dict(body, question=body['question'].replace('握着','没有握着'))
        self.assertNotEqual(execution_key(body,{}), execution_key(revised,{}))
        self.assertNotEqual(question_key(body), question_key(revised))
        self.assertEqual(execution_key(body,{}), execution_key(dict(body, accepted=True),{}))

    def test_pairs_and_metadata_fail_closed(self):
        validate([self.row(), self.row('screen')])
        for rows in ([self.row()], [self.row(),dict(self.row('screen'),split='new_eval')],
                     [dict(self.row(),semantic_answer='left'),self.row('screen')]):
            with self.assertRaises(ValueError): validate(rows)

    def test_audit_keeps_single_representation_render_failure(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from mirrorframe.io import write_json,write_jsonl,sha256
        from mirrorframe.query_repair_v3 import adapt
        from mirrorframe.visual_assistance import render,VARIANTS
        from mirrorframe.visual_prep_smoke import answer_prompt
        from mirrorframe.visual_question_audit import audit
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'source.png'
            im=Image.new('RGB',(40,40),'white');im.save(image)
            rows=[self.row(),self.row('screen')]
            for r in rows:
                r.update(image=str(image),image_sha256=sha256(image))
                r['question_version']=question_key(r)
            tool=dict(version='visual_assistance_v1',is_gold=False,evidence_verified=False,
                status='ok',failure_kind=None,query_trace=adapt(rows[0]['question']),
                observations=dict(target_box=[5,5,12,12],subject_box=[2,2,35,35],
                                  anonymous_anchors=[[10,10],[20,10]]),
                dense_points=[dict(index=j,position=p,available=True) for j,p in
                              [(5,[10,10]),(6,[20,10]),(7,[9,20])]],edges=[[5,6],[5,7]],
                calls=[],tool_calls=0,elapsed_seconds=0)
            views={}
            for v in VARIANTS:
                if v=='V3':
                    with patch('mirrorframe.visual_assistance.ImageDraw.Draw',side_effect=OSError('synthetic failure')):
                        views[v]=render(im,tool,v,root/(v+'.png'))
                else:views[v]=render(im,tool,v,root/(v+'.png'))
            key=execution_key(rows[0],{})
            cache=root/'cache.json'
            write_json(cache,dict(key=key,backend={},image_sha256=sha256(image),tool=tool,views=views,
                origin={'historical_cost_not_recharged':False},dispatch_and_render_seconds=0))
            mappings=[dict(question_id=r['question_id'],question_version=r['question_version'],
                question=r['question'],execution_key=key,execution_file=str(cache),execution_sha256=sha256(cache),
                views={v:dict(meta,prompt=answer_prompt(r['question'],meta['coordinates'])) for v,meta in views.items()})
                for r in rows]
            write_jsonl(root/'all_question_views.jsonl',mappings)
            write_jsonl(root/'inputs.jsonl',rows)
            with patch('mirrorframe.visual_question_audit.load',return_value=({'backend':{}},rows)),\
                 patch('mirrorframe.visual_question_audit.ROOT',root),\
                 patch('mirrorframe.visual_question_audit.ART',root):
                result=audit('all')
            stats=result['by_split']['new_train']
            self.assertEqual(stats['render_failure:V3'],1)
            self.assertEqual(stats['fallback:V3'],1)
            self.assertEqual(stats['comparable_pixels:V2->V3'],0)
            self.assertEqual(stats['changed_pixels:V2->V3'],0)


if __name__ == '__main__':
    unittest.main()
