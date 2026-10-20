"""Synthetic receipt/state and training-gate tests; never produce real approvals."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from mirrorframe.visual_questions import digest, question_key
from mirrorframe.visual_question_review import apply_receipts
from mirrorframe.visual_training_prep import require_formal


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image=Path(self.temp.name)/'image.png';Image.new('RGB',(100,100)).save(self.image)
        self.rows=[];self.labels=[];self.geos=[];self.base={}
        for sid in ('a','b'):
            points={s+'_'+j:None for s in ('left','right') for j in ('shoulder','elbow','wrist','hip','knee','ankle')}
            points.update(left_shoulder=[40,25],right_shoulder=[60,25])
            snap=dict(questions={'body':'男孩的手属于其自身的左侧还是右侧？',
                                 'screen':'男孩的手中心位于该人物双肩中点的画面左侧还是画面右侧？'},
                answers={'body':'left','screen':'left'},owner_box=[0,0,100,100],
                target_box=[10,20,20,30],keypoints=points)
            self.base[sid]=snap
            self.geos.append(dict(pair_id=sid,geometry={k:v for k,v in snap.items() if k not in ('questions','answers')}))
            for f in ('body','screen'):
                r=dict(question_id=sid+'_'+f,pair_id=sid,source_group=sid,image=str(self.image),
                       image_sha256='pixels',question=snap['questions'][f],frame=f,split='new_train',
                       part='upper',accepted=False)
                r['question_version']=question_key(r);self.rows.append(r)
                self.labels.append(dict(question_id=r['question_id'],question_version=r['question_version'],
                                        semantic_answer='left',accepted=False))
        self.plan=dict(groups=[dict(group=1,members=['a','b'],sampled_id='a')])

    def receipt(self,sid='a',decision='confirmed',snapshot=None):
        return dict(pair_id=sid,reviewer_id='synthetic_test_only',reviewed_at='2026-10-20T00:00:00Z',
            decision=decision,snapshot=deepcopy(snapshot or self.base[sid]),
            base_snapshot_sha256=digest(self.base[sid]),notes='Synthetic test, discarded')

    def apply(self,receipts,previous=None):
        return apply_receipts(self.rows,self.labels,self.geos,self.base,self.plan,receipts,previous)

    def test_no_receipt_no_acceptance(self):
        rows,_,_,checks,states=self.apply([])
        self.assertFalse(any(r['accepted'] for r in rows));self.assertEqual(checks,{})

    def test_sample_approval_does_not_fabricate_human_checks(self):
        rows,labels,_,checks,states=self.apply([self.receipt()])
        self.assertTrue(all(r['accepted'] for r in rows))
        self.assertEqual(set(checks),{'a'})
        self.assertFalse(states[1]['human_checked'])
        self.assertIsNone(labels[-1]['human_review'])

    def test_error_requires_whole_original_group(self):
        _,_,_,checks,states=self.apply([self.receipt(decision='corrected')])
        self.assertTrue(all(r['expanded'] for r in states))
        self.assertFalse(any(r['group_passed'] for r in states))
        rows,_,_,_,states=self.apply([self.receipt('b')],checks)
        self.assertTrue(all(r['accepted'] for r in rows))
        self.assertTrue(all(r['expanded'] for r in states))

    def test_unresolved_geometry_blocks_group(self):
        _,_,_,checks,_=self.apply([self.receipt(decision='invalid')])
        rows,*_=self.apply([self.receipt('b')],checks)
        self.assertFalse(any(r['accepted'] for r in rows))
        s=deepcopy(self.base['a']);s['keypoints']['left_shoulder']=None
        with self.assertRaises(ValueError):self.apply([self.receipt(decision='corrected',snapshot=s)])

    def test_question_revision_only_changes_relevant_identity(self):
        s=deepcopy(self.base['a']);s['questions']['body']='前景男孩的手属于其自身的左侧还是右侧？'
        rows,*_=self.apply([self.receipt(decision='corrected',snapshot=s)])
        changed=[r['question_id'] for r,old in zip(rows,self.rows) if r['question_version']!=old['question_version']]
        self.assertEqual(changed,['a_body'])
        s=deepcopy(self.base['a']);s['answers']['body']='right'
        rows,*_=self.apply([self.receipt(decision='corrected',snapshot=s)])
        self.assertEqual([r['question_version'] for r in rows],[r['question_version'] for r in self.rows])

    def test_reject_stale_or_silent_revision(self):
        r=self.receipt();r['base_snapshot_sha256']='stale'
        with self.assertRaises(ValueError):self.apply([r])
        r=self.receipt();r['snapshot']['questions']['body']='modified'
        with self.assertRaises(ValueError):self.apply([r])
        r=self.receipt();r['reviewer_id']=''
        with self.assertRaises(ValueError):self.apply([r])

    def test_formal_gate_never_accepts_preview_or_wrong_size(self):
        r=dict(accepted=False,split='new_train',pair_id='a',target={'semantic_answer':'left'})
        with self.assertRaises(ValueError):require_formal([r],1)
        r['accepted']='false'
        with self.assertRaises(ValueError):require_formal([r],1)
        r['accepted']=True
        with self.assertRaises(ValueError):require_formal([r],640)
        self.assertEqual(require_formal([r],1),[r])
        r['target']['body_identity']='left'
        with self.assertRaises(ValueError):require_formal([r],1)

    def test_import_creates_loadable_version_and_ordered_replacement_request(self):
        import json
        from unittest.mock import patch
        from mirrorframe.io import write_json,write_jsonl,sha256
        from mirrorframe.visual_questions import backend_identity,load
        from mirrorframe.visual_question_review import ingest
        root=Path(self.temp.name)/'version';prep=Path(self.temp.name)/'prep'
        root.mkdir();prep.mkdir()
        for name,rows in [('inputs.jsonl',self.rows),('supervision.jsonl',self.labels),
                          ('review_geometry.jsonl',self.geos)]:
            write_jsonl(root/name,rows)
        write_json(root/'spotcheck_plan.json',self.plan)
        write_json(root/'manifest.json',dict(backend=backend_identity(),smoke_pair_ids=['a','b'],
            artifacts={p.name:sha256(p) for p in root.iterdir()}))
        write_jsonl(prep/'pending_packet.jsonl',[{'sample_id':'used'}])
        write_jsonl(prep/'queue.jsonl',[
            dict(sample_id='eval',destination='internal_eval',part='human_upper_limb'),
            dict(sample_id='used',destination='train',part='human_upper_limb'),
            dict(sample_id='next',destination='train',part='human_upper_limb'),
            dict(sample_id='later',destination='train',part='human_upper_limb')])
        receipt=Path(self.temp.name)/'synthetic_receipt.json'
        write_json(receipt,dict(plan_sha256=sha256(root/'spotcheck_plan.json'),
            parent_manifest_sha256=sha256(root/'manifest.json'),receipts=[self.receipt(decision='invalid')]))
        before=sha256(root/'inputs.jsonl')
        with patch('mirrorframe.visual_question_review.ROOT',root),patch('mirrorframe.visual_question_review.PREP',prep):
            out=ingest(receipt,root)
        _,rows=load(out)
        self.assertFalse(any(r['accepted'] for r in rows))
        request=json.loads((out/'replacement_request.json').read_text())
        self.assertEqual([r['sample_id'] for r in request['candidates']],['next'])
        self.assertEqual(sha256(root/'inputs.jsonl'),before)
        self.assertEqual(json.loads((out/'manifest.json').read_text())['unresolved_pairs'],['a'])


if __name__=='__main__':unittest.main()
