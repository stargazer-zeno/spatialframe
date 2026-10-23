"""Exercise runtime isolation, strict scoring and the fixed visual SFT matrix.

Usage: python -m unittest discover -s tests -p test_visual_sft_eval.py -v.
Fixtures contain no real model or GPU; raw outputs include deliberate failures.
"""
import unittest
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from mirrorframe.visual_sft_eval import payload, unique
from mirrorframe.visual_sft_report import summarize, integer_counts, comparisons_available
from mirrorframe.visual_prep_smoke import answer_prompt
from mirrorframe.visual_training_prep import MATRIX
from mirrorframe.visual_sft_report import report
from mirrorframe.io import write_json, write_jsonl, sha256


class VisualSFTEvaluationTests(unittest.TestCase):
    def test_payload_allowlist_and_stale_question(self):
        row = dict(question_id='q', question_version='v', question='当前题', gold='left', pair_answer='right')
        obs = dict(question_id='q', question_version='v', gold='right',
                   views={'C0': dict(image='pixels.png', coordinates='', prompt=answer_prompt('当前题'))})
        self.assertEqual(payload(row, obs, 'C0'), dict(image='pixels.png', prompt=answer_prompt('当前题')))
        obs['question_version']='old'
        with self.assertRaises(ValueError): payload(row, obs, 'C0')

    def test_failures_remain_in_pair_denominator(self):
        gold=[];records=[]
        for pair in range(2):
            for frame in ('body','screen'):
                qid=str(pair)+frame
                gold.append(dict(question_id=qid,pair_id=str(pair),source_group=str(pair),frame=frame,
                                 part='upper',semantic_answer='left'))
                raw='{"semantic_answer":"left"}' if qid!='1screen' else 'left'
                records.append(dict(question_id=qid,semantic_answer='left' if qid!='1screen' else None,
                                    raw=dict(text=raw,generated_tokens=3)))
        m,detail=summarize(gold,records)
        self.assertEqual((m['n'],m['correct'],m['pair_n'],m['pair_correct']),(4,3,2,1))
        self.assertEqual(m['status_counts']['format_failure'],1)
        self.assertEqual(m['body_recall']['left']['recall'],1)
        records[-1]['raw']['text']='{"semantic_answer":"left","semantic_answer":"left"}'
        self.assertEqual(integer_counts(gold,records),(3,1))

    def test_matrix_and_duplicate_rejection(self):
        cells={(g,v):{} for g,vv in MATRIX.items() for v in vv}
        self.assertEqual(len(cells),19)
        self.assertIn((('V320-Repeat','V2'),('V640','V2')),comparisons_available(cells))
        comparisons=comparisons_available(cells)
        self.assertEqual(len(comparisons),len(set(comparisons)))
        for before,after in [('T','V2'),('V2','V3'),('V3','V4'),('V2','VT')]:
            self.assertIn((('V640',before),('V640',after)),comparisons)
        with self.assertRaises(ValueError): unique([{'question_id':'x'},{'question_id':'x'}])

    def test_independent_json_object_boundary_matches_strict_parser(self):
        from mirrorframe.input_variants import parse
        texts = ['{"semantic_answer":"left"}', '{"semantic_answer":"right"}',
                 '[["semantic_answer","left"]]', '[["semantic_answer","right"]]',
                 '[[["semantic_answer","left"]]]',
                 '{"semantic_answer":[["semantic_answer","left"]]}',
                 '{"semantic_answer":"left","semantic_answer":"left"}',
                 '{"semantic_answer":"left","semantic_answer":"right"}',
                 '{"semantic_answer":{"semantic_answer":"left"}}']
        for text in texts:
            for side in ('left','right'):
                with self.subTest(text=text,side=side):
                    gold=[dict(question_id='q',pair_id='p',semantic_answer=side)]
                    records=[dict(question_id='q',raw=dict(text=text))]
                    expected=int(parse(text,'C0')[0] == side)
                    self.assertEqual(integer_counts(gold,records),(expected,expected))

    def test_complete_report_from_raw_with_failure(self):
        prior=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp); questions=root/'questions';questions.mkdir()
                tool=root/'tool.json';write_json(tool,dict(tool=dict(status='ok',calls=[])))
                rows=[];labels=[];views={}
                for split in ('calibration','old_dev','new_eval'):
                    for frame in ('body','screen'):
                        qid=split+frame
                        rows.append(dict(question_id=qid,question_version='version',question='题',pair_id=split,
                                         source_group=split,frame=frame,part='upper',split=split,accepted=True))
                        labels.append(dict(question_id=qid,question_version='version',accepted=True,
                                           semantic_answer='left',label_origin='pairs.jsonl'))
                        views[qid]=dict(question_id=qid,question_version='version',execution_key='key',
                                        execution_sha256=sha256(tool),execution_file=str(tool),
                                        views={v:dict(image='x.png',coordinates='',prompt=answer_prompt('题'),
                                                      image_sha256='pixels',render_seconds=1.,fallback=False)
                                               for v in ('C0','T','V1','V2','V3','V4','VT')})
                write_jsonl(questions/'supervision.jsonl',labels)
                protocol=root/'protocol.json';write_json(protocol,{'frozen':True})
                vp=root/'views.jsonl';write_jsonl(vp,[])
                identity=dict(path='adapter',sha256={'weights':'digest'})
                runs=[]
                for group,variants in MATRIX.items():
                    run=root/group;run.mkdir();runs.append(str(run));records=[]
                    for row in rows:
                        for v in variants:
                            raw='{"semantic_answer":"left"}' if v!='V3' else 'left'
                            from mirrorframe.input_variants import parse
                            answer,reason=parse(raw,'C0')
                            records.append(dict(question_id=row['question_id'],question_version='version',
                                                group=group,variant=v,model_input=payload(row,views[row['question_id']],v),
                                                image_sha256='pixels',execution_key='key',execution_sha256=sha256(tool),
                                                fallback=False,raw=dict(text=raw,generated_tokens=3),semantic_answer=answer,reason=reason))
                    write_jsonl(run/'predictions.jsonl',records)
                    write_json(run/'status.json',dict(status='complete',completed=len(records),raw_sha256=sha256(run/'predictions.jsonl')))
                    write_json(run/'config.json',dict(resource_root=str(root),questions=str(questions),views=str(vp),
                        protocol=str(protocol),protocol_sha256=sha256(protocol),views_sha256=sha256(vp),question_manifest_sha256='manifest',
                        group=group,variants=variants,splits=['calibration','old_dev','new_eval'],adapter=identity))
                def prep(q,v,p,g,vv,ss):return {},rows,views,vv
                with patch('mirrorframe.visual_sft_report.prepared',side_effect=prep),patch('mirrorframe.visual_sft_report.checkpoint_identity',return_value=identity):
                    report(runs,root/'report')
                summary=json.loads((root/'report/metrics.json').read_text())
                self.assertEqual(summary['metrics']['calibration']['V640/V3']['correct'],0)
                self.assertEqual(summary['metrics']['calibration']['V640/V3']['n'],2)
                for split in ('calibration','old_dev','new_eval'):
                    for before,after in [('T','V2'),('V2','V3'),('V3','V4'),('V2','VT')]:
                        comparison=summary['comparisons'][split]['V640/'+before+'__V640/'+after]
                        self.assertIn('net_change_ci95',comparison)
                        self.assertIn('net_change_ci95',comparison['pairs'])
                self.assertEqual(json.loads((root/'report/verification.json').read_text())['answers'],114)
                self.assertTrue((root/'report/review.html').is_file())
        finally:os.chdir(prior)


if __name__ == '__main__': unittest.main()
