"""Exercise the V5 RGB shortcut on toy paint patches and bulbs only.

Run: python -B -m unittest discover -s tests -p 'test_v5_pixels.py' -v.
Tests create private temporary PNGs and public query rows, without renderer data.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v5_pixels as baseline


ROLES = ['blue', 'red', 'green']


def toy():
    """A faces image right, B faces up, target above and between both."""
    im = Image.new('RGB', (280, 220), (170, 170, 170))
    d = ImageDraw.Draw(im)
    d.rectangle((25, 135, 105, 175), fill=(20, 90, 225))
    d.rectangle((200, 115, 240, 195), fill=(220, 30, 30))
    d.rectangle((120, 20, 160, 60), fill=(20, 155, 80))
    for side in (-12, 12):
        for delta, rgb in ((31, (255, 255, 220)), (-31, (110, 18, 35))):
            for x, y in [(65+delta, 155+side), (220+side, 155-delta)]:
                d.rectangle((x-2,y-2,x+2,y+2), fill=rgb)
    return im


class PixelBaseline(unittest.TestCase):
    def test_direction_crossing_and_camera_control(self):
        image = np.asarray(toy())
        lamps, fixed = baseline.predict(image, ROLES)
        self.assertEqual(lamps, [[1, 1, 0, 1], [0, 1, 0, 0]])
        self.assertEqual(fixed, [[1, 1, 1, 1], [1, 1, 0, 0]])
        reversed_roles = ['red', 'blue', 'green']
        changed, _ = baseline.predict(image, reversed_roles)
        self.assertEqual(changed, [list(reversed(axis)) for axis in lamps])

    def test_heading_missing_and_unseen_paint(self):
        image = toy()
        ImageDraw.Draw(image).rectangle((25, 135, 105, 175), fill=(20, 90, 225))
        lamps, fixed = baseline.predict(np.asarray(image), ROLES)
        self.assertEqual(lamps, [[None,1,None,1], [None,1,None,0]])
        self.assertNotIn(None, fixed[0])
        absent = baseline.predict(np.asarray(image), ['blue', 'red', 'yellow'])
        self.assertTrue(all(x is None for p in absent for axis in p for x in axis))

    def test_public_only_limit_unreadable_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            data = Path(tmp)
            (data/'images').mkdir()
            (data/'public').mkdir()
            toy().save(data/'images/a.png')
            public = data/'public/train.jsonl'
            rows = [dict(id=k, group=k, roles=ROLES, image=f'images/{k}.png')
                    for k in ('a','missing')]
            public.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            out = data/'new/pixels.jsonl'
            baseline.infer(data, 'train', out)
            for p in (out, out.with_name('pixels_camera.jsonl')):
                a, b = map(json.loads, p.read_bytes().splitlines())
                self.assertEqual(set(a), {'id','pred'})
                self.assertEqual(b, {'id':'missing','pred':[[None]*4]*2})
            with self.assertRaises(FileExistsError):
                baseline.infer(data, 'train', out)
            limited = data/'first.jsonl'
            baseline.infer(data, 'train', limited, 1)
            self.assertEqual(len(limited.read_bytes().splitlines()), 1)

    def test_reject_nonpublic_fields_or_paths(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            data = Path(tmp)
            (data/'public').mkdir()
            for i, extra in enumerate([dict(extra='unavailable'), dict(image='../unused.png')]):
                row = dict(id='example', group='toy', roles=ROLES, image='images/a.png')
                row.update(extra)
                (data/'public/train.jsonl').write_text(json.dumps(row)+'\n')
                with self.assertRaises(ValueError):
                    baseline.infer(data, 'train', data/f'{i}.jsonl')
