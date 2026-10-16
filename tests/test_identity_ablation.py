"""Check independent ablation supervision and accepted train/evaluation isolation.

Run with unittest discover; inputs are accepted fixture rows, outputs assertions.
"""
import copy
import unittest
from mirrorframe.identity_ablation import partition, supervision, MAIN
from mirrorframe.io import read_jsonl

class IdentityAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row=next(r for r in read_jsonl(MAIN) if r['split']=='train')

    def test_state_increment_is_identity_only(self):
        row=self.row
        gprompt,g,_=supervision(row,'G',1);iprompt,i,_=supervision(row,'I',1)
        self.assertEqual({k:v for k,v in i['state'].items() if k!='body_identity'},g['state'])
        self.assertEqual(g['semantic_answer'],i['semantic_answer'])
        self.assertEqual(iprompt.replace(', and body_identity (the target limb anatomical left or right)',''),gprompt)
        self.assertNotIn('body_identity',g['state'])

    def test_answer_tasks_identical(self):
        expected=supervision(self.row,'A',0)
        for g in ('A','G','I'):self.assertEqual(supervision(self.row,g,0),expected)
        self.assertEqual(supervision(self.row,'A',1),expected)

    def test_gold_never_enters_prompt(self):
        changed=copy.deepcopy(self.row)
        changed['semantic_answer']='right' if self.row['semantic_answer']=='left' else 'left'
        changed['body_identity']='right' if self.row['body_identity']=='left' else 'left'
        changed['human_review']['confirmed_fields']['identity']=changed['body_identity']
        changed['target_box']=[1,2,3,4];changed['human_review']['confirmed_fields']['target_box']=[1,2,3,4]
        for g in ('A','G','I'):
            for slot in (0,1):self.assertEqual(supervision(self.row,g,slot)[0],supervision(changed,g,slot)[0])

    def test_reject_nontrain_or_unaccepted(self):
        for field,value in [('split','dev'),('evidence_verified',True),('label_origin','prediction')]:
            row=dict(self.row);row[field]=value
            with self.assertRaises(ValueError):supervision(row,'I',1)

    def test_disjoint_source_partitions(self):
        parts=partition()
        self.assertEqual({k:len(v)//2 for k,v in parts.items()},dict(train=320,calibration=53,dev_old=80,dev_new=20))

if __name__=='__main__':unittest.main()
