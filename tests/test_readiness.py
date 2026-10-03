import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mirrorframe.io import sha256, write_json
from mirrorframe.readiness import ACCEPTED, PACKET, check, gpu_status


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        repo = Path(__file__).resolve().parents[1]
        shutil.copytree(repo / ACCEPTED, self.root / ACCEPTED)
        (self.root / PACKET).parent.mkdir(parents=True)
        shutil.copyfile(repo / PACKET, self.root / PACKET)
        images = self.root / 'data/mirrorqa_dedup_v1/images'
        images.parent.mkdir(parents=True)
        images.symlink_to(repo / 'data/mirrorqa_dedup_v1/images', target_is_directory=True)
        self.busy = {'available': True, 'candidate_indices': [], 'devices': []}

    def test_migration_without_private_submission_or_runs(self):
        result = check(self.root, gpu=self.busy)
        self.assertTrue(result['accepted_diagnostic_data']['valid'])
        self.assertTrue(result['cpu_diagnostic_preparation_ready'])
        self.assertFalse(result['raw_submission_revalidation']['available'])
        self.assertFalse(result['local_resources']['old_p0_runs_present'])
        self.assertTrue(result['historical_completion']['assisted_review_recorded_complete'])
        self.assertFalse(result['formal_evidence_training_ready'])
        self.assertFalse(result['inference_resource_candidate_ready'])
        self.assertFalse((self.root / 'artifacts/readiness.json').exists())

    def test_missing_model_and_busy_gpu_are_separate(self):
        model = self.root / 'model'
        result = check(self.root, model, self.busy)
        self.assertEqual(len(result['pending_inputs']), 2)
        model.mkdir()
        (model / 'config.json').write_text('{}')
        (model / 'model.safetensors').write_bytes(b'fixture')
        result = check(self.root, model, self.busy)
        self.assertEqual(len(result['pending_inputs']), 1)
        idle = {'available': True, 'candidate_indices': [2], 'devices': []}
        self.assertTrue(check(self.root, model, idle)['inference_resource_candidate_ready'])

    def test_hash_mismatch_blocks_data(self):
        with (self.root / ACCEPTED / 'pairs.jsonl').open('a') as f:
            f.write('\n')
        result = check(self.root, gpu=self.busy)
        self.assertFalse(result['cpu_diagnostic_preparation_ready'])
        self.assertIn('hash mismatch', result['accepted_diagnostic_data']['errors'][0])

    def test_group_leakage_even_with_updated_hash(self):
        p = self.root / ACCEPTED / 'pairs.jsonl'
        rows = [json.loads(s) for s in p.read_text().splitlines()]
        train = next(r['source_group'] for r in rows if r['split'] == 'train')
        dev_pair = next(r['pair_id'] for r in rows if r['split'] == 'dev')
        for row in rows:
            if row['pair_id'] == dev_pair:
                row['source_group'] = train
        p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        mp = self.root / ACCEPTED / 'manifest.json'
        manifest = json.loads(mp.read_text())
        manifest['artifact_sha256'][str(ACCEPTED / 'pairs.jsonl')] = sha256(p)
        write_json(mp, manifest)
        result = check(self.root, gpu=self.busy)
        self.assertIn('crosses train/dev', result['accepted_diagnostic_data']['errors'][0])

    def test_missing_gpu_tool(self):
        with patch('mirrorframe.readiness.subprocess.run', side_effect=FileNotFoundError('no GPU tool')):
            self.assertFalse(gpu_status()['available'])


if __name__ == '__main__':
    unittest.main()
