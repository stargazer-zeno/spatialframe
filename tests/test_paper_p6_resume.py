"""Exercise P6c whole-question recovery at rotated offsets and partial JSONL writes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from paper_p6_resume import complete_lines, validate_sequence
from paper_p6_publish import discarded_work, receipt_origins
from mirrorframe.io import sha256


class ResumeTests(unittest.TestCase):
    def test_partial_and_torn_trials_never_advance_the_question(self):
        arms = ['Always-Skip', 'Always-Call', 'Balanced-Pareto']
        ids = ['a', 'b', 'c']
        actions = dict(a=False, b=True, c=False)
        data = [dict(id='b', arm=arm, call=arm != 'Always-Skip') for arm in arms[1:] + arms[:1]]
        extra = dict(id='c', arm='Balanced-Pareto', call=False)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rows'
            for n in range(5):
                part = (data + [extra])[:n]
                p.write_bytes(b''.join(json.dumps(v).encode() + b'\n' for v in part) + b'{"id":')
                recovered = complete_lines(p)
                self.assertEqual(recovered, part)
                self.assertEqual(validate_sequence(recovered, ids, arms, 1, actions), n // 3)
            p.write_bytes(b'invalid complete record\n')
            with self.assertRaises(ValueError):
                complete_lines(p)

    def test_rotation_duplicates_and_action_mismatches_are_rejected(self):
        arms = ['Always-Skip', 'Always-Call', 'Balanced-Pareto']
        ids = ['a', 'b']
        actions = dict(a=False, b=True)
        first = dict(id='b', arm='Always-Call', call=True)
        cases = [[dict(id='b', arm='Always-Skip', call=False)], [first, first],
                 [first, dict(id='b', arm='Balanced-Pareto', call=False)]]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_sequence(case, ids, arms, 1, actions)

    def test_only_unselected_and_unfinished_requests_are_overhead(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            row = dict(id='a', arm='Always-Call', attempts=1, usage_receipts=1,
                       prompt_tokens=7, completion_tokens=3, api_seconds=2., wall_seconds=5.)
            extra = dict(id='b', arm='Always-Skip', attempts=0, usage_receipts=0,
                         prompt_tokens=0, completion_tokens=0, api_seconds=0., wall_seconds=.5)
            (raw/'measurements.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(extra)+'\n')
            for key in ('a','b'):
                parent=raw/'Always-Call'/key/'audit_attempts'
                parent.mkdir(parents=True)
                receipt={'seconds':2.,'raw':{'usage':{'prompt_tokens':7,'completion_tokens':3}}} if key=='a' else {}
                (parent/'00.json').write_text(json.dumps(receipt))
            result=discarded_work(raw,[row])
            self.assertEqual((result['attempts'],result['usage_receipts'],result['prompt_tokens']),(1,0,0))
            self.assertEqual((result['completed_trials'],result['accepted_trials'],result['timed_seconds']),(1,1,.5))
            with self.assertRaises(ValueError):
                discarded_work(raw,[extra])

    def test_segmented_report_reads_original_rows_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            folder=run/'merged'
            raw=run/'source'
            folder.mkdir()
            raw.mkdir()
            amendment=run/'question_resume_v1/amendment.json'
            amendment.parent.mkdir()
            amendment.write_text('{}')
            (raw/'binding.json').write_text('{}')
            data=[dict(id='a',arm=i) for i in range(3)]
            (raw/'measurements.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in data))
            part=dict(source='source',first_index=0,questions=1,rows=sha256(raw/'measurements.jsonl'),
                      binding=sha256(raw/'binding.json'))
            (folder/'segments.json').write_text(json.dumps([part]))
            binding=dict(mode='segmented',segments=sha256(folder/'segments.json'),amendment=sha256(amendment))
            origins,_=receipt_origins(run,folder,data,binding)
            self.assertEqual(origins,[raw]*3)
            with self.assertRaises(ValueError):
                receipt_origins(run,folder,list(reversed(data)),binding)
