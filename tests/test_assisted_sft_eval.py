"""Reject smoke, mismatched protocols and modified SFT adapters before evaluation.

Usage: unittest discovery; temporary synthetic adapter artifacts exercise lineage
checks without loading any GPU model or changing real experimental records.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from mirrorframe.assisted_sft_eval import adapter_identity
from mirrorframe.io import write_json, sha256


class AdapterLineageTests(unittest.TestCase):
    def test_only_complete_matching_unchanged_adapter_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'run';run.mkdir();(run/'adapter').mkdir()
            write_json(root/'protocol.json',{'frozen':True})
            (run/'adapter/weights').write_bytes(b'original weights')
            write_json(run/'config.json',{'protocol_sha256':sha256(root/'protocol.json')})
            summary=dict(status='training_complete',micro_steps=1280,optimizer_steps=160,
                         adapter_sha256={'adapter/weights':sha256(run/'adapter/weights')})
            write_json(run/'training.json',summary)
            with patch('mirrorframe.assisted_sft_eval.ROOT',root):
                self.assertEqual(adapter_identity(run),summary)
                for updates in ({'status':'smoke_complete'},{'micro_steps':1279},{'optimizer_steps':159}):
                    write_json(run/'training.json',dict(summary,**updates))
                    with self.assertRaises(ValueError):adapter_identity(run)
                write_json(run/'training.json',summary)
                (run/'adapter/weights').write_bytes(b'changed')
                with self.assertRaises(ValueError):adapter_identity(run)
                (run/'adapter/weights').write_bytes(b'original weights')
                write_json(root/'protocol.json',{'frozen':'changed'})
                with self.assertRaises(ValueError):adapter_identity(run)


if __name__=='__main__':unittest.main()
