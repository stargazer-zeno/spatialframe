"""Reject incomplete, edited or miscovered raw trajectories before training.

Run with unittest discovery. Temporary raw files exercise integrity gates; no
model, optimizer or project artifact is modified by these tests.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from mirrorframe.io import write_json,write_jsonl,sha256
from mirrorframe.trajectory_training import completed_records


class TrajectoryTrainingTests(unittest.TestCase):
    def test_completion_hash_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir()
            raw=run/'raw.jsonl';write_jsonl(raw,[dict(sample_id='a')])
            index=dict(path=str(run),status='complete',raw_sha256=sha256(raw))
            with patch('mirrorframe.trajectory_training.ROOT',root):
                def load():return completed_records('index.json','raw.jsonl','raw_sha256',{'a':{}})
                write_json(root/'index.json',index)
                self.assertEqual(set(load()[0]),{'a'})
                write_json(root/'index.json',dict(index,status='running'))
                with self.assertRaisesRegex(ValueError,'completed'):load()
                write_json(root/'index.json',index)
                write_jsonl(raw,[dict(sample_id='a'),dict(sample_id='a')])
                with self.assertRaisesRegex(ValueError,'raw changed'):load()
                write_json(root/'index.json',dict(index,raw_sha256=sha256(raw)))
                with self.assertRaisesRegex(ValueError,'coverage'):load()
                write_jsonl(raw,[dict(sample_id='unexpected')])
                write_json(root/'index.json',dict(index,raw_sha256=sha256(raw)))
                with self.assertRaisesRegex(ValueError,'coverage'):load()
