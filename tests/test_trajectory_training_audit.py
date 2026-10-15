"""Check training audit rejection of wrong order, steps, token counts and loss.

Usage: unittest discovery. A character tokenizer tests audit bookkeeping only;
actual model-token boundaries are checked separately by check_trajectory_mask.
"""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class CharacterTokenizer:
    def encode(self,text,add_special_tokens=False):return list(text)


class TrainingAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts=Path(__file__).resolve().parents[1]/'scripts'
        spec=importlib.util.spec_from_file_location('trajectory_training_auditor',scripts/'check_trajectory_training.py')
        cls.audit=importlib.util.module_from_spec(spec)
        with patch.object(sys,'path',[str(scripts),*sys.path]):spec.loader.exec_module(cls.audit)

    def fixture(self):
        rows=[dict(sample_id='a',task='decision',target=dict(action='locate')),
              dict(sample_id='a',task='tool_answer',target=dict(semantic_answer='left'))]
        steps=[]
        for number,row in enumerate(rows,1):
            count=len(self.audit.dumps(row['target'])+'<|im_end|>\n')
            steps.append(dict(micro_step=number,sample_id=row['sample_id'],task=row['task'],optimizer_step=number//2,
                              loss=.5,supervised_tokens=count,input_tokens=count+150,visual_tokens=24))
        return rows,steps

    def test_valid_order_and_count(self):
        rows,steps=self.fixture()
        self.assertEqual(self.audit.check_steps(rows,steps,CharacterTokenizer(),2),sum(s['supervised_tokens'] for s in steps))

    def test_corrupt_training_records_rejected(self):
        rows,steps=self.fixture()
        for key,value in [('sample_id','dev_sample'),('optimizer_step',4),('supervised_tokens',999),
                          ('loss',float('inf')),('visual_tokens',0)]:
            changed=copy.deepcopy(steps);changed[0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.audit.check_steps(rows,changed,CharacterTokenizer(),2)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            self.audit.check_steps(rows,steps[:1],CharacterTokenizer(),2)

    def test_state_target_preserves_accepted_answer(self):
        row=dict(semantic_answer='left',frame='body',body_identity='right',target_box=[1,2,3,4],owner_box=[0,0,8,8])
        target=self.audit.accepted_target(row,True)
        self.assertEqual(target['semantic_answer'],'left')
        self.assertEqual(target['state']['body_identity'],'right')
