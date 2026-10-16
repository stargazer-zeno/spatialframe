"""Check matched supervision isolation and fixed labels without loading a model.

Usage: unittest discovery. Inputs are accepted labels; no artifacts are changed.
"""
import copy
import unittest
from mirrorframe.identity_match import partition,supervision,smoke_rows

class IdentityMatchTests(unittest.TestCase):
    def test_only_auxiliary_differs(self):
        sets=partition();different=0
        for row in sets['train']:
            original=copy.deepcopy(row)
            for slot in (0,1):
                a,ta,ka=supervision(row,'M_ID',slot);b,tb,kb=supervision(row,'M_REP',slot)
                self.assertEqual(a,b);self.assertEqual(ka,kb)
                self.assertNotIn(row['sample_id'],a)
                if slot==0:self.assertEqual(ta,tb)
                else:
                    self.assertEqual(ta['state']['auxiliary_side'],row['body_identity'])
                    self.assertEqual(tb['state']['auxiliary_side'],row['semantic_answer'])
                    different+=ta!=tb
                    ta['state'].pop('auxiliary_side');tb['state'].pop('auxiliary_side');self.assertEqual(ta,tb)
            self.assertEqual(row,original)
        self.assertEqual(different,206)
    def test_invalid_group(self):
        with self.assertRaises(ValueError):supervision(partition()['train'][0],'I',1)
    def test_no_split_overlap(self):
        sets=partition()
        for a,rows in sets.items():
            for b,other in sets.items():
                if a!=b:self.assertFalse({r['source_group'] for r in rows}&{r['source_group'] for r in other})

class StrictMatchReportTests(unittest.TestCase):
    def test_rejects_arrays_duplicates_and_prose(self):
        from mirrorframe.identity_match_report import strict_answer
        for text in ('[["semantic_answer","left"]]', '{"semantic_answer":"left","semantic_answer":"right"}', '```json\n{"semantic_answer":"left"}\n```', '{"semantic_answer":"left","extra":1}'):
            self.assertIsNone(strict_answer(text))
        self.assertEqual(strict_answer('{"semantic_answer":"left"}'),'left')
