"""Test portable paths and pinned download retries without network or weights.

Usage: python -m unittest discover -s tests -p test_model_setup.py -v
Inputs: temporary fake snapshots. Outputs: assertions; temporary files are removed.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mirrorframe.model_download import download_model, MARKER
from mirrorframe.model_paths import DEFAULT_MODEL_DIR, resolve_model_path, model_files_present


class ModelSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'model'
        self.names = ['config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'model.safetensors']
        self.api = Mock()
        self.api.model_info.return_value = SimpleNamespace(sha='a' * 40,
            siblings=[SimpleNamespace(rfilename=n) for n in self.names])

    def write_snapshot(self, **kwargs):
        self.assertEqual(kwargs['revision'], 'a' * 40)
        for name in self.names:
            (Path(kwargs['local_dir']) / name).write_text('{}')

    def test_path_precedence(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(resolve_model_path(), DEFAULT_MODEL_DIR)
            with patch.dict('os.environ', {'SPATIALFRAME_MODEL_DIR': '/env/model'}):
                self.assertEqual(resolve_model_path(), Path('/env/model'))
                self.assertEqual(resolve_model_path('/explicit'), Path('/explicit'))

    def test_pin_and_cached_success(self):
        loader = Mock(side_effect=self.write_snapshot)
        result = download_model(self.root, api=self.api, downloader=loader)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(len(result['files']), 4)
        self.assertTrue(model_files_present(self.root))
        download_model(self.root, api=Mock(side_effect=AssertionError()), downloader=loader)
        self.assertEqual(loader.call_count, 1)
        self.api.model_info.assert_called_once_with('Qwen/Qwen3.5-4B', revision='main')
        with self.assertRaisesRegex(ValueError, 'revision differs'):
            download_model(self.root, revision='different')

    def test_alternate_repository_is_pinned_and_cannot_replace_default(self):
        loader = Mock(side_effect=self.write_snapshot)
        result = download_model(self.root, api=self.api, downloader=loader, repo_id='Qwen/Qwen3.5-9B')
        self.assertEqual(result['repo_id'], 'Qwen/Qwen3.5-9B')
        self.api.model_info.assert_called_once_with('Qwen/Qwen3.5-9B', revision='main')
        self.assertEqual(loader.call_args.kwargs['repo_id'], 'Qwen/Qwen3.5-9B')
        with self.assertRaisesRegex(ValueError, 'another model'):
            download_model(self.root, api=self.api, downloader=loader)
        download_model(self.root, api=self.api, downloader=loader, repo_id='Qwen/Qwen3.5-9B')
        self.assertEqual(loader.call_count, 1)

    def test_collection_resolution_preserves_flat_model(self):
        child = self.root / 'Qwen3.5-4B'
        child.mkdir(parents=True)
        self.assertEqual(resolve_model_path(self.root), child)
        (self.root / 'config.json').write_text('{}')
        self.assertEqual(resolve_model_path(self.root), self.root)

    def test_retry_reuses_commit_after_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'network interrupted'):
            download_model(self.root, api=self.api, downloader=Mock(side_effect=RuntimeError('network interrupted')))
        state = json.loads((self.root / MARKER).read_text())
        self.assertEqual(state['status'], 'failed')
        self.assertFalse(model_files_present(self.root))
        result = download_model(self.root, api=self.api, downloader=self.write_snapshot)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(self.api.model_info.call_count, 1)

    def test_partial_snapshot_not_ready(self):
        with self.assertRaisesRegex(ValueError, 'incomplete snapshot'):
            download_model(self.root, api=self.api, downloader=lambda **kw: None)
        self.assertFalse(model_files_present(self.root))

    def test_missing_file_triggers_repair(self):
        download_model(self.root, api=self.api, downloader=self.write_snapshot)
        (self.root / 'config.json').unlink()
        self.assertFalse(model_files_present(self.root))
        loader = Mock(side_effect=self.write_snapshot)
        download_model(self.root, downloader=loader)
        loader.assert_called_once()
        self.assertTrue(model_files_present(self.root))

    def test_existing_unmanaged_directory_preserved(self):
        self.root.mkdir()
        (self.root / 'user-file').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'unmanaged'):
            download_model(self.root, api=self.api)
        self.assertEqual((self.root / 'user-file').read_text(), 'keep')
        self.api.model_info.assert_not_called()


if __name__ == '__main__':
    unittest.main()
