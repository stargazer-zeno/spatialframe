"""Check missing-only tool preparation rejects stale inputs and answer leakage.

Run with unittest discovery; exercises public queue identity without API/GPU.
"""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('missing',Path(__file__).resolve().parents[1]/'scripts/annotation/prepare_missing_human_tools.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class MissingTests(unittest.TestCase):
    def test_exact_missing_set_and_public_identity(self):
        q=dict(question='raised hand',image='/image',image_sha256='hash',pair_id='s',part='arm')
        r=dict(q,id='q',question_id='q',category='human',prior_status='not_run',route='limb_v3',options=[],evidence_verified=False)
        m.validate_rows([r],{'q':q},{'q':{}})
        for bad in [dict(r,question='other hand'),dict(r,semantic_answer='left'),dict(r,prior_status='unavailable'),dict(r,route='face_pixel_api')]:
            with self.assertRaises(AssertionError):m.validate_rows([bad],{'q':q},{'q':{}})
        with self.assertRaises(AssertionError):m.validate_rows([r],{'q':q},{'q':{},'other':{}})
        with self.assertRaises(AssertionError):m.validate_rows([r,r],{'q':q},{'q':{}})
