"""Synthetic CPU regression for scripts/v5_probe.py, with no benchmark input.

Use PYTHONPATH=src:scripts python -B -m unittest discover -s tests -p test_v5_probe.py.
The fixtures include a partial final batch and a larger training manifest.
"""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v5_probe as probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train_dir = self.root / 'train'
        self.dev_dir = self.root / 'dev'
        self.train_dir.mkdir()
        self.dev_dir.mkdir()
        self.gold = self.root / 'train.jsonl'
        self.rng = torch.Generator().manual_seed(5)
        self.ids = [str(n) for n in range(33)]
        self.part(self.train_dir, 0, self.ids[:17])
        self.part(self.train_dir, 1, self.ids[17:])
        self.dev_ids = ['dev-b', 'dev-a']
        self.direct = self.part(self.dev_dir, 0, self.dev_ids)
        with self.gold.open('x') as stream:
            for key in ['unused', *reversed(self.ids)]:
                row = dict(id=key, d=[[.6, .8], [-.8, .6]], f=[[1., 0.], [0., 1.]],
                           y=[[1, 1, 0, 1], [0, 1, 0, 0]])
                print(json.dumps(row), file=stream)

    def part(self, folder, index, ids):
        x = torch.randn(len(ids), 2, 4, 12, generator=self.rng)
        direct = (x[..., 0] > 0).int()
        torch.save(dict(ids=ids, features=x, direct=direct, binding='encoder1'),
                   folder / f'part-{index:03d}.pt')
        return direct

    def run_probe(self, mode, folder, *args):
        cache = self.train_dir if mode == 'train' else self.dev_dir
        command = [mode, '--features', str(cache), '--device', 'cpu', '--out',
                   str(self.root/folder), *map(str, args)]
        with contextlib.redirect_stdout(io.StringIO()):
            return probe.main(command)

    def fit(self, folder, epochs, *args):
        return self.run_probe('train', folder, '--gold', self.gold, '--epochs', epochs, *args)

    def test_resume_matches_uninterrupted_reloads_and_blind_files(self):
        full = self.fit('full', 2)
        old = self.fit('start', 1)
        self.fit('resume', 2, '--resume', self.root/'start')
        self.assertEqual(old['checkpoint_sha256'], probe.digest(self.root/'start/last.pt'))
        a = probe.load(self.root/'full/last.pt')
        b = probe.load(self.root/'resume/last.pt')
        self.assertEqual(a['orders'], b['orders'])
        for order in a['orders']:
            self.assertEqual(sorted(order), list(range(len(self.ids))))
        self.assertEqual(a['config']['train_ids'], self.ids)
        self.assertTrue(all(e['steps'] == 2 for e in full['history']))
        for arm in probe.OBJECTIVES:
            for key, tensor in a['heads'][arm].items():
                self.assertTrue(torch.equal(tensor, b['heads'][arm][key]))
            for slot in b['optimizers'][arm]['state'].values():
                self.assertEqual(slot['step'].item(), 4)
            self.assertEqual(a['history'][-1]['arms'][arm]['loss'],
                             b['history'][-1]['arms'][arm]['loss'])
        self.gold.unlink()  # Evaluation has no access to training supervision.
        first = self.run_probe('eval', 'pred', '--fit', self.root/'full')
        second = self.run_probe('eval', 'again', '--fit', self.root/'resume')
        self.assertEqual(first['files'], second['files'])
        self.assertEqual(set(first['files']), {f'{arm}.jsonl' for arm in (*probe.OBJECTIVES, 'direct')})
        for name, digest in first['files'].items():
            path = self.root/'pred'/name
            self.assertEqual(probe.digest(path), digest)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['id'] for r in rows], self.dev_ids)
            self.assertTrue(all(set(r) == {'id', 'pred'} for r in rows))
            preds = torch.tensor([r['pred'] for r in rows])
            self.assertEqual(preds.shape, (2, 2, 4))
            self.assertTrue(((preds == 0) | (preds == 1)).all())
            if name == 'direct.jsonl':
                self.assertTrue(torch.equal(preds, self.direct))

    def test_incompatible_inputs_and_overwrite(self):
        self.fit('fit', 1)
        with self.assertRaises(FileExistsError):
            self.fit('fit', 1)
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.fit('other', 2, '--resume', self.root/'fit/last.pt', '--seed', 77)
        self.part(self.dev_dir, 0, self.ids[:1])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.run_probe('eval', 'pred', '--fit', self.root/'fit')
        path = self.dev_dir/'part-000.pt'
        row = probe.load(path)
        row.update(ids=['different'], binding='encoder2')
        torch.save(row, path)
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.run_probe('eval', 'pred', '--fit', self.root/'fit')
        self.assertFalse((self.root/'pred').exists())

    def test_malformed_caches(self):
        path = self.dev_dir/'part-000.pt'
        base = probe.load(path)
        for field, value in [('binding', ''), ('ids', ['same', 'same']),
                             ('y', 0), ('direct', torch.full_like(base['direct'], 2)),
                             ('features', torch.full_like(base['features'], float('nan')))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                torch.save({**base, field: value}, path)
                probe.cache(self.dev_dir)

    def test_training_gold_key_integrity(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            probe.supervision(self.gold, ['never-seen'])
        with self.gold.open('a') as stream:
            print('{"id":"0"}', file=stream)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            probe.supervision(self.gold, self.ids)
