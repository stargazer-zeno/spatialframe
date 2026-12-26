"""Test MQ20 human-review filters and coverage on synthetic records.

Usage: python -B -m unittest discover -s tests -p 'test_mq20_evidence.py' -v.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq20_evidence import confirmed, inside, matched, whitelist


class ReviewTests(unittest.TestCase):
    def test_packet_does_not_certify_a_box(self):
        fields = dict(target_box=[0,1,4,8], identity="left", answerable=True,
                      pair_verified=True)
        r = dict(**fields, status="pending", human_review=None)
        self.assertFalse(confirmed(r,False))
        r["human_review"] = dict(confirmed_fields=fields)
        self.assertFalse(confirmed(r,False))
        r["status"] = "human_reviewed"
        self.assertTrue(confirmed(r,False))
        self.assertFalse(confirmed(dict(r, target_box=[2,2,4,4]),False))
        self.assertFalse(confirmed(dict(r,body_identity="right"),True))
        self.assertTrue(confirmed(dict(r,body_identity="left"),True))

    def test_only_training_body_rows(self):
        a,b = "mq_"+"a"*20, "mq_"+"b"*20
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"rows.jsonl"
            rows = [dict(pair_id=i,frame=f,split=s) for i in (a,b)
                    for f in ("body","screen") for s in ("train","dev")]
            p.write_text("".join(json.dumps(x)+"\n" for x in rows))
            self.assertEqual(whitelist(p,{a},True),{a:rows[0]})
            p.write_text(p.read_text()+json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                whitelist(p,{a},True)

    def test_coverage_including_boundary_and_ambiguous(self):
        self.assertEqual(inside([(0,0),(1,1)],(0,0,1,1)),2)
        ix = np.arange(6).reshape(-1,2)
        mask = np.array([0,1,1,1,0,0],bool)
        self.assertEqual(matched(ix,mask),dict(both=1,one=1,none=1))
