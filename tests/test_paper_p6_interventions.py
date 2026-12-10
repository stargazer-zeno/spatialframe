"""Verify the P6 intervention geometry, four-way flip, and API usage accounting."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p6_intervene import crop,disjoint
from paper_p6_causal import flip_option
from paper_p6_live import usage
from paper_p6_publish import verify_request_cost
from paper_p6_delivery import test_counts as parse_suite
from paper_p4_sft import idle


class InterventionTests(unittest.TestCase):
    def test_requested_board_is_checked_against_allowed_idle_boards(self):
        with patch('paper_p4_sft.free_gpus',return_value=([('1','uuid1'),('2','uuid2')],'snapshot')), \
                patch('paper_p4_sft.subprocess.check_output',return_value=''), patch.dict('os.environ'):
            self.assertEqual(idle('2'),('uuid2','snapshot'))
            self.assertEqual(idle(),('uuid1','snapshot'))
            with self.assertRaises(ValueError):
                idle('0')

    def test_delivery_accepts_finished_suite_only(self):
        self.assertEqual(parse_suite('Ran 11 tests in 1.2s\n\nOK (skipped=1)\n')['passed'],10)
        for partial in ('test_example ... ok','Ran 11 tests in 1.2s\n\nFAILED (failures=1)'):
            with self.assertRaises(ValueError):
                parse_suite(partial)

    def test_flipping_a_foot_preserves_depth_across_permutations(self):
        opts=['A. Right hind','B. Left front','C. Right front','D. Left hind']
        self.assertEqual([flip_option(i,opts) for i in range(4)],[3,2,1,0])

    def test_crop_clips_to_frame_and_keeps_both_boxes(self):
        self.assertEqual(crop([[0,12,20,30],[75,10,96,90]],100,100),[0,0,100,100])
        self.assertTrue(disjoint([0,0,10,10],[10,0,20,10]))
        self.assertFalse(disjoint([0,0,11,10],[10,0,20,10]))

    def test_usage_counts_retries_only_once_each(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'items/id/pixel_audit_attempts'
            path.mkdir(parents=True)
            (path/'00.json').write_text(json.dumps(dict(status='error',seconds=1)))
            rec=dict(raw=dict(usage=dict(prompt_tokens=10,completion_tokens=3,prompt_tokens_details=dict(cached_tokens=4))),seconds=2)
            (path/'01.json').write_text(json.dumps(rec))
            (path.parent/'pixel_audit.json').write_text(json.dumps(rec))
            totals=usage(root)
            cache=dict(attempts_reporting_cache=0,attempts_with_cached_tokens=0,reported_cached_input_tokens=0)
            self.assertEqual(verify_request_cost(root,dict(totals,call=True),cache),2)
            self.assertEqual(cache,dict(attempts_reporting_cache=1,attempts_with_cached_tokens=1,reported_cached_input_tokens=4))
            with self.assertRaisesRegex(ValueError,'usage differs'):
                verify_request_cost(root,dict(totals,call=True,prompt_tokens=11))
            self.assertEqual((totals['attempts'],totals['usage_receipts'],totals['api_seconds'],
                              totals['prompt_tokens'],totals['completion_tokens']),(2,1,3,10,3))
