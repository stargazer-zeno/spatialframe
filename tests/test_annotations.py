import tempfile
import unittest
from pathlib import Path

from mirrorframe.annotations import export_pairs, review_annotations
from mirrorframe.annotation_ui import build_ui
from mirrorframe.evaluate import evaluate
from mirrorframe.io import write_jsonl, read_jsonl
from mirrorframe.relations import read_relation


class AnnotationTests(unittest.TestCase):
    def record(self, annotator):
        return {'sample_id':'s','image':'i.png','question':'Which raised hand?',
            'image_width':100,'image_height':100,'status':'submitted','annotator_id':annotator,
            'answerable':True,'identity':'left','visibility':'visible','target_box':[70,10,90,30],
            'owner_box':[10,0,95,100],'keypoints':{'left_shoulder':[60,40],'right_shoulder':[40,40]},
            'target_description':'raised hand','owner_description':'person','notes':''}

    def test_independent_review_and_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.record('a');b=self.record('b')
            for name,rows in [('packet',[a]),('a',[a]),('b',[b])]:write_jsonl(root/name,rows)
            report=review_annotations(root/'packet',root/'a',root/'b',root/'report')
            self.assertEqual(report['identity_agreement'],1)
            self.assertTrue(report['human_adjudication_required'])
            adjudicated={**a,'status':'adjudicated','reviewer_ids':['a','b'],'adjudicator_id':'c',
                'pair_verified':True,'pair_questions':{'body':'Which hand is raised?','screen':'Where is it relative to shoulder midpoint?'}}
            write_jsonl(root/'adjudicated',[adjudicated])
            write_jsonl(root/'selection',[{'sample_id':'s','image':'i.png','source_group':'g','part':'human_upper_limb','pilot_split':'train'}])
            export_pairs(root/'adjudicated',root/'selection',root/'pairs')
            rows=read_jsonl(root/'pairs')
            self.assertEqual([r['semantic_answer'] for r in rows],['left','right'])
            self.assertEqual(rows[0]['reviewer_ids'],['a','b'])
            adjudicated['reviewer_ids']=['a','a'];write_jsonl(root/'adjudicated',[adjudicated])
            with self.assertRaises(ValueError):export_pairs(root/'adjudicated',root/'selection',root/'pairs')

    def test_blind_ui_rejects_gold(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_jsonl(root/'packet',[{'answer':'A'}])
            with self.assertRaises(ValueError):build_ui(root/'packet',root,root/'ui')

    def test_format_failure_not_abstention(self):
        report=evaluate([{'sample_id':'a','semantic_answer':'left'}],
            [{'sample_id':'a','semantic_answer':'unknown','reason':'invalid_response: malformed JSON'}])
        self.assertEqual(report['malformed'],1)
        self.assertEqual(report['abstained'],0)
        self.assertEqual(report['coverage'],0)

    def test_screen_and_body_relations(self):
        state={'frame':'screen','target_box':[70,10,90,30],'owner_box':[10,0,95,100],'anchor':[50,40]}
        self.assertEqual(read_relation(state,(100,100)),'right')
        state['anchor']=[80,40]
        self.assertEqual(read_relation(state,(100,100)),'unknown')
        state.update(frame='body',body_identity='left')
        self.assertEqual(read_relation(state,(100,100)),'left')
        self.assertEqual(read_relation({'frame':'three_dimensional'},(100,100)),'unknown')


if __name__=='__main__':unittest.main()
