"""Exercise P6c whole-question recovery at rotated offsets and partial JSONL writes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from paper_p6_resume import complete_lines, validate_sequence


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
