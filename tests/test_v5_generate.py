"""Test crossed car geometry, held-out palettes, visibility and exact regeneration.

Run python -B -m unittest discover -s tests -p 'test_v5_generate.py' -v.
Uses original tiny temporary CPU scenes only; no external inputs or weights.
"""
import contextlib
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v5_generate as gen


class Cars(unittest.TestCase):
    def test_polarity_and_cross_order(self):
        c = math.sqrt(.5)
        d = [(c,c), (-c,c)]
        f = [(0,1), (1,0)]
        y, gap = gen.labels(d, f)
        self.assertEqual(y, [[1, 1, 1, 0], [1, 0, 0, 0]])
        self.assertAlmostEqual(gap, c)
        mirrored = gen.labels([(-x,z) for x,z in d], [(-x,z) for x,z in f])[0]
        self.assertEqual(mirrored[0], y[0])
        self.assertEqual(mirrored[1], [1-i for i in y[1]])

    def test_camera_check_detects_label_and_pose_corruption(self):
        scene = gen.candidate(random.Random(741))
        gen.audit(scene)
        scene['y'][1][2] ^= 1
        with self.assertRaisesRegex(ValueError, 'answer'):
            gen.audit(scene)
        scene['y'][1][2] ^= 1
        scene['f'][0] = tuple(-v for v in scene['f'][0])
        with self.assertRaisesRegex(ValueError, 'vector'):
            gen.audit(scene)

    def test_palette_combinations_and_target_balance(self):
        rng = random.Random(8)
        train = gen.role_order('train', 1200, rng)
        dev = gen.role_order('dev', 200, rng)
        self.assertEqual((len(set(train)), len(set(dev))), (18, 6))
        self.assertTrue(set(map(frozenset, train)).isdisjoint(map(frozenset, dev)))
        for roles in (train, dev):
            for trio in set(map(frozenset, roles)):
                block = [r for r in roles if frozenset(r) == trio]
                for role in range(3):
                    counts = [sum(r[role] == color for r in block) for color in trio]
                    self.assertLessEqual(max(counts)-min(counts), 1)

    def test_tiny_reproducible_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            a, b = [Path(tmp)/k for k in ('a','b')]
            for root in (a, b):
                gen.generate(root, 1, 1, 123)
            def digests(folder):
                return {p.relative_to(folder):sha256(p.read_bytes()).hexdigest()
                        for p in folder.rglob('*') if p.is_file()}
            self.assertEqual(digests(a), digests(b))
            with self.assertRaises(FileExistsError):
                gen.generate(a, 1, 1, 321)
            self.assertEqual(digests(a), digests(b))

    def test_manifest_counts_geometry_and_visible_color_regions(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)/'output'
            gen.generate(root, 9, 6, 20261224)
            info = json.loads((root/'manifest.json').read_bytes())
            groups, hashes = set(), set()
            for split, count in [('train',9), ('dev',6)]:
                def records(parent):
                    return list(map(json.loads, (parent/(split+'.jsonl')).read_bytes().splitlines()))
                rows, public, sealed = map(records, (root, root/'public', root/'sealed'))
                self.assertEqual(len(rows), count)
                self.assertEqual(info[split]['questions'], count*8)
                for row, query, evidence in zip(rows, public, sealed, strict=True):
                    self.assertEqual(set(query), {'id','roles','image','group'})
                    self.assertEqual(query, {key:row[key] for key in query})
                    self.assertEqual(evidence['id'], row['id'])
                    self.assertNotIn(row['group'], groups)
                    groups.add(row['group'])
                    gen.audit(evidence)
                    self.assertEqual(evidence['y'], row['y'])
                    self.assertGreaterEqual(evidence['gap'], gen.MIN_GAP)
                    path = root/row['image']
                    checksum = sha256(path.read_bytes()).hexdigest()
                    self.assertEqual(evidence['sha256'], checksum)
                    self.assertNotIn(checksum, hashes)
                    hashes.add(checksum)
                    with Image.open(path) as im:
                        self.assertEqual(im.size, (gen.SIZE, gen.SIZE))
                        for color, box in zip(row['roles'], evidence['boxes'], strict=True):
                            region = np.asarray(im.crop(tuple(map(round, box))), dtype=int)
                            close = np.max(abs(region-gen.COLORS[color]), axis=2) < 35
                            self.assertGreater(int(close.sum()), 12)
                y = np.array([r['y'] for r in rows])
                for i, axis in enumerate(['front', 'right']):
                    self.assertEqual(info[split][axis+'_ones'], y[:,i].sum(0).tolist())
                    changed = [(y[:,i,a] != y[:,i,b]).sum() for a,b in gen.PAIRS]
                    self.assertEqual(info[split][axis+'_changes'], changed)
