"""Reject confounded frame-pair supervision in the independent delivery audit.

Usage: unittest discovery. Synthetic fixtures exercise mapping, prompt isolation,
source sharing and completeness; they are not accepted experimental examples.
"""
import copy
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_frame_pair import check_targets, DUAL_HEADER


class FramePairAuditTests(unittest.TestCase):
    def setUp(self):
        self.gold={};self.prompts={};self.data={g:[] for g in ('PAIR','REPEAT')}
        for pid,answers in [('p0',('left','left')),('p1',('left','right'))]:
            for frame,answer in zip(('body','screen'),answers):
                sid=pid+'_'+frame
                self.gold[sid]=dict(pair_id=pid,frame=frame,source_group=pid,question='Which '+frame+' side?',semantic_answer=answer)
                self.prompts[sid]='Single: '+self.gold[sid]['question']
            for slot in range(4):
                first=pid+('_body' if slot in (0,2) else '_screen')
                for group in self.data:
                    ids=[first] if slot<2 else [first,pid+('_screen' if slot==2 else '_body') if group=='PAIR' else first]
                    values=[self.gold[q]['semantic_answer'] for q in ids]
                    prompt=self.prompts[first] if slot<2 else DUAL_HEADER+'Question 1: '+self.gold[ids[0]]['question']+'\nQuestion 2: '+self.gold[ids[1]]['question']
                    target=dict(semantic_answer=values[0]) if slot<2 else dict(answer_1=values[0],answer_2=values[1])
                    self.data[group].append(dict(sample_id=pid,pair_id=pid,slot=slot,image=pid+'.jpg',image_sha256='image',source_group=pid,relation='same' if pid=='p0' else 'opposite',split='train',view='original',evidence_verified=False,question_ids=ids,question_answers=values,prompt=prompt,target=target,task='answer' if slot<2 else 'dual'))
        for records in self.data.values():random.Random(20260920).shuffle(records)

    def audit(self):
        return check_targets(self.gold,self.data['PAIR'],self.data['REPEAT'],self.prompts)

    def test_correct_truthful_balanced_design(self):
        result=self.audit()
        self.assertEqual(result['answer_value_exposures'],12)
        self.assertEqual(result['different_targets'],2)
        self.assertEqual(result['different_prompts'],4)

    def test_gold_hint_in_shared_prompt_rejected(self):
        for records in self.data.values():records[0]['prompt']+=' Answer: left'
        with self.assertRaises(AssertionError):self.audit()

    def test_wrong_second_answer_rejected(self):
        row=next(r for r in self.data['PAIR'] if r['pair_id']=='p1' and r['slot']==2)
        row['target']['answer_2']='left'
        with self.assertRaises(AssertionError):self.audit()

    def test_repeated_question_cannot_replace_cross_frame(self):
        index=next(i for i,r in enumerate(self.data['PAIR']) if r['slot']==2)
        self.data['PAIR'][index]=copy.deepcopy(self.data['REPEAT'][index])
        with self.assertRaises(AssertionError):self.audit()

    def test_duplicate_slot_cannot_replace_missing(self):
        for records in self.data.values():records[1]=copy.deepcopy(records[0])
        with self.assertRaises(AssertionError):self.audit()

    def test_group_dependent_image_rejected(self):
        self.data['PAIR'][0]['image']='another.jpg'
        with self.assertRaises(AssertionError):self.audit()
