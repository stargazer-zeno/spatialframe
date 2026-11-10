"""Validate blind API payload and reject unsafe review formats; no network calls."""
import json
from pathlib import Path
import tempfile
import unittest
from mirrorframe.vlm_review_api import messages, parse_review


class ReviewTests(unittest.TestCase):
    def test_public_payload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'secret_sample_left.jpg';p.write_bytes(b'pixels')
            payload=json.dumps(messages(p,'current question'))
            self.assertNotIn(str(p),payload)
            self.assertNotIn('secret_sample_left',payload)
            self.assertIn('current question',payload)
            with self.assertRaises(TypeError):messages(p,{'gold':'left'})

    def test_invalid_geometry_and_uncertainty(self):
        obj=dict(answer='uncertain',confidence=.2,owner_description='person',target_description='hidden hand',owner_box=None,target_box=None,reason='occluded')
        self.assertEqual(parse_review(json.dumps(obj))['answer'],'uncertain')
        for box in ([2,2,1,3],[0,0,1001,1000],[0,0,float('nan'),3]):
            with self.assertRaises(ValueError):parse_review(json.dumps(dict(obj,target_box=box)))
        with self.assertRaises(ValueError):parse_review(json.dumps(dict(obj,confidence=True)))
