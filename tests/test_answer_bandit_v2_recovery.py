"""Verify legacy Init metadata handling without bypassing learned-adapter checks.

Usage: unittest discovery. Inputs: temporary checkpoint metadata; output: checks.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).resolve().parents[1]/'scripts/audit_answer_bandit_v2_recovery.py'
spec=importlib.util.spec_from_file_location('v2_recovery_audit',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RecoveryHashTests(unittest.TestCase):
    def test_pinned_init_does_not_parse_incompatible_training_metadata(self):
        c={'initial_adapter':{'path':'/missing/legacy/adapter','sha256':{'weight':'pinned'}},'initial_lora_sha256':'init'}
        self.assertEqual(m.expected_checkpoint_hash(dict(c['initial_adapter']),c),'init')
    def test_new_checkpoint_requires_epoch_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'training.json';p.write_text(json.dumps({'final_lora_sha256':'trained'}))
            c={'initial_adapter':{'path':'old'},'initial_lora_sha256':'init'}
            self.assertEqual(m.expected_checkpoint_hash({'path':d+'/adapter'},c),'trained')
            p.write_text(json.dumps({'final_trainable_sha256':'legacy'}))
            with self.assertRaises(KeyError):m.expected_checkpoint_hash({'path':d+'/adapter'},c)

class RecoveryFreezeTests(unittest.TestCase):
    def test_missing_or_wrong_evaluation_cannot_open_endpoint(self):
        from mirrorframe.answer_bandit_v2_recovery import freeze_models
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);train=root/'repeat_RL_20261120';train.mkdir()
            (train/'training.json').write_text(json.dumps({'epochs':[{'adapter':{'path':'fixed'},'final_lora_sha256':'trained'}]}))
            ev=root/'dev_repeat_RL_20261120';ev.mkdir();status=ev/'status.json'
            status.write_text(json.dumps({'status':'failed'}))
            c={'initial_adapter':{'path':'old'},'initial_lora_sha256':'init'}
            with self.assertRaises(ValueError):freeze_models(root,c)
            status.write_text(json.dumps({'status':'complete','epochs':[{'reload_error':0.,'checkpoint':{'path':'wrong'},'metrics':{'n':104}}]}))
            with self.assertRaises(ValueError):freeze_models(root,c)
