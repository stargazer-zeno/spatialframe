"""Regression tests for paired P5 uncertainty and seal-before-scoring ordering."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p5_final_score import bootstrap, score
from paper_p5_usage import new_totals, include


class P5FinalTests(unittest.TestCase):
    def test_cluster_replicates_keep_related_questions_together(self):
        interval = bootstrap(['x','x','y'])
        self.assertEqual(interval(np.asarray([[1,1,-1]])),[-100.,100.])
        self.assertEqual(interval(np.zeros((3,3))),[0.,0.])

    def test_resource_totals_include_unmetered_transport_errors_and_billed_invalid_formats(self):
        totals=new_totals()
        include(totals,'timeout',None,{},3.)
        usage=dict(prompt_tokens=100,completion_tokens=6,total_tokens=106,
                   billing_usage=dict(gemini_usage_metadata=dict(thoughtsTokenCount=5,
                       promptTokensDetails=[dict(modality='IMAGE',tokenCount=80),dict(modality='TEXT',tokenCount=20)])))
        include(totals,'invalid_json',200,dict(model='gemini-3.8-flash',usage=usage),7.)
        self.assertEqual((totals['requests'],totals['usage_receipts'],totals['total_tokens']),(2,1,106))
        self.assertEqual((totals['thinking_tokens'],totals['image_tokens'],totals['request_seconds']),(5,80,10.))

    def test_grading_requires_all_blind_files(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            (run/'blind').mkdir()
            (run/'blind/seal.json').write_text('{"files":{}}')
            with self.assertRaisesRegex(ValueError,'incomplete blind seal'):
                score(run,run/'report')
            self.assertFalse((run/'report').exists())
