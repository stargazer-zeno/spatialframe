"""Check delivery gating, executed source hashes and actual unittest logs.

Usage: python -m unittest discover -s tests -p test_visual_sft_delivery.py -v.
No GPU, browser, real runs or acceptance artifacts are touched by these tests.
"""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('visual_sft_delivery',Path(__file__).resolve().parents[1]/'scripts/check_visual_sft_delivery.py')
delivery=importlib.util.module_from_spec(spec);spec.loader.exec_module(delivery)


class DeliveryTests(unittest.TestCase):
    def test_source_snapshot_hashes_not_resource_root_git_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);snapshot=root/'source_snapshot';snapshot.mkdir()
            hashes={}
            for name in delivery.CORE_MODULES:
                content=('executed '+name).encode();(snapshot/name).write_bytes(content)
                hashes[name]=hashlib.sha256(content).hexdigest()
            (root/'config.json').write_text(json.dumps(dict(source_commit='resource-root-only',
                provenance=dict(source_sha256=hashes))))
            checked=delivery.source_identity(root)
            self.assertEqual(checked['source_sha256'],hashes)
            self.assertEqual(checked['recorded_source_commit'],'resource-root-only')
            module=snapshot/delivery.CORE_MODULES[0];module.write_text('changed')
            with self.assertRaises(ValueError):delivery.source_identity(root)
            module.unlink()
            with self.assertRaises(ValueError):delivery.source_identity(root)

    def test_refuse_active_or_failed_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for state in ('running','partial_failure','report_or_checks_failed'):
                (root/'stage_status.json').write_text(json.dumps(dict(status=state)))
                with self.assertRaises(ValueError):delivery.require_terminal(dict(output=temp))
            self.assertFalse((root/'acceptance.json').exists())

    def test_parse_real_test_count_and_reject_failed_log(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'tests.log'
            path.write_text('test_a ... ok\n\nRan 227 tests in 13.456s\n\nOK\n')
            result=delivery.unittest_result(path)
            self.assertEqual(result['tests'],227)
            self.assertEqual(result['seconds'],13.456)
            path.write_text('Ran 227 tests in 13.456s\n\nOK\n{"fixture stdout": true}\n')
            self.assertEqual(delivery.unittest_result(path)['result'],'OK')
            for text in ('Ran 227 tests in 13.456s\nFAILED (failures=1)\n', 'OK\n', 'Ran 2 tests in 1.0s\nOK\nRan 2 tests in 1.0s\nOK\n', 'Ran 227 tests in 13.456s\nOK\nFAILED (errors=1)\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):delivery.unittest_result(path)

    def test_all_six_terminal_shapes_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);groups=sorted(delivery.GROUPS)
            def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            save(root/'stage_status.json',dict(status='experiments_complete_pending_acceptance',report_exit_code=0,tests_exit_code=0))
            workers=[dict(groups=groups[:3]),dict(groups=groups[3:])]
            for i,w in enumerate(workers):
                save(root/f'worker_{i}.json',dict(status='complete',groups={g:dict(status='complete',exit_code=0) for g in w['groups']}))
                for g in w['groups']:
                    save(root/g/'training/status.json',dict(status='training_complete'))
                    save(root/g/'evaluation/status.json',dict(status='complete'))
            self.assertEqual(delivery.require_terminal(dict(output=temp,workers=workers)),root)
            save(root/groups[0]/'training/status.json',dict(status='training'))
            with self.assertRaises(ValueError):delivery.require_terminal(dict(output=temp,workers=workers))


if __name__=='__main__':unittest.main()
