"""Regression tests for paired P5 uncertainty and seal-before-scoring ordering."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p5_final_score import bootstrap, score


class P5FinalTests(unittest.TestCase):
    def test_cluster_replicates_keep_related_questions_together(self):
        interval = bootstrap(['x','x','y'])
        self.assertEqual(interval(np.asarray([[1,1,-1]])),[-100.,100.])
        self.assertEqual(interval(np.zeros((3,3))),[0.,0.])

    def test_grading_requires_all_blind_files(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            (run/'blind').mkdir()
            (run/'blind/seal.json').write_text('{"files":{}}')
            with self.assertRaisesRegex(ValueError,'incomplete blind seal'):
                score(run,run/'report')
            self.assertFalse((run/'report').exists())
