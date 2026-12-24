"""CPU-only tests for pinned local recovery. No network, weight or GPU required.

Run: python -B -m unittest discover -s tests -p test_v4_restore.py -v
Uses tiny temporary files and simulated byte ranges. Writes only test fixtures.
"""
import io
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import v4_restore_downloads as transfer
import v4_restore_mirrorqa as mirror
import v4_restore_s0 as s0
import v4_s3_population as population


class Recovery(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_resume_preserves_prefix(self):
        path = self.root / 'p.part'
        src = b'0123456789abcdef'
        path.write_bytes(src[:4])
        calls = []

        def block(url, start, end, size):
            calls.append((start, end))
            return src[start:end]
        with patch.object(transfer, 'block', block), patch.object(transfer, 'CHUNK', 5):
            transfer.transfer('mock', path, len(src), 2)
            transfer.transfer('mock', path, len(src), 2)
        self.assertEqual(path.read_bytes(), src)
        self.assertEqual(sorted(calls), [(4, 9), (9, 14), (14, 16)])
        with self.assertRaises(ValueError):
            transfer.transfer('mock', path, 10, 1)

    def test_codeload_resumes_only_an_identical_prefix(self):
        path = self.root / 'source.zip.part'
        path.write_bytes(b'abc')
        with patch.object(transfer, 'block', return_value=b'abcdef'):
            transfer.transfer('https://codeload.github.com/test', path, 6, 1)
        self.assertEqual(path.read_bytes(), b'abcdef')

    def test_bad_partial_preserved_and_retryable(self):
        path = self.root / 'model.part'
        path.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            transfer.publish_verified(path, self.root / 'model', False)
        self.assertFalse(path.exists())
        backup, = self.root.glob('model.part.bad-*')
        self.assertEqual(backup.read_bytes(), b'bad')
        self.assertFalse((self.root / 'model').exists())

    def test_wrong_partial_response_rejected(self):
        for status, value in [(200, 'bytes 2-4/6'), (206, 'bytes 1-3/6')]:
            reply = io.BytesIO(b'abc')
            reply.status = status
            reply.headers = {'Content-Range': value}
            with patch.object(transfer, 'urlopen', return_value=reply), self.assertRaises(ValueError):
                transfer.block('https://example.invalid/test', 2, 5, 6)

    def test_different_bytes_are_not_republished(self):
        file = self.root / 'image.jpg'
        mirror.publish(file, b'old')
        mirror.publish(file, b'old')
        with self.assertRaises(ValueError):
            mirror.publish(file, b'new')
        self.assertEqual(file.read_bytes(), b'old')
        with self.assertRaises(ValueError):
            mirror.checked(b'new', sha256(b'old').hexdigest())

    def test_labels_must_align_even_with_valid_file_digests(self):
        pins = {}
        for folder, uid in [('public_inputs', 'a'), ('sealed_gold', 'b')]:
            key = folder + '/test.jsonl'
            data = json.dumps({'id': uid}).encode()
            mirror.publish(self.root / key, data)
            pins[key] = sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, 'unaligned'):
            s0.verify(self.root, 'test', pins)

    def test_no_duplicate_mirror_ids(self):
        with self.assertRaises(ValueError):
            mirror.unique([{'id': 'a'}, {'id': 'a'}])

    def test_migration_requires_the_preexisting_scope(self):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads((root / 'reports/v4_github/data/manifest.json').read_bytes())
        self.assertEqual(population.MIGRATION_SCOPE, reference['scope'])
        self.assertEqual(set(population.MIRROR_TEST), {'public_inputs', 'sealed_gold'})
        self.assertNotEqual(*population.MIRROR_TEST.values())
