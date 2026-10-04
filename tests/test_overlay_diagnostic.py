"""Check overlay experiment isolation and faithful geometric rendering.

Usage: unittest discovery; accepted question structure and synthetic RGB images
are inputs. Outputs assertions only; no model, annotation mutation or GPU needed.
"""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA, model_input, prompt as old_prompt, select
from mirrorframe.overlay_diagnostic import GROUPS, STYLE, prompt, render


class OverlayTests(unittest.TestCase):
    def test_no_gold_review_or_identity_leak(self):
        row = select(read_jsonl(DATA), 'dev')[0]
        changed = copy.deepcopy(row)
        for key in ('semantic_answer', 'frame', 'sample_id', 'pair_id', 'source_group',
                    'human_review', 'machine', 'body_identity', 'image', 'split'):
            changed[key] = 'SECRET'
        for group in GROUPS:
            self.assertEqual(prompt(row,group), prompt(changed,group))
            self.assertNotIn('left_shoulder', prompt(row,group))
            self.assertNotIn('right_shoulder', prompt(row,group))

    def test_baseline_exact_and_visual_comparisons_same_prompt(self):
        for row in select(read_jsonl(DATA),'smoke'):
            for g in 'AD':
                self.assertEqual(prompt(row,g), old_prompt(model_input(row,g)))
            for g in ('VB','VC','VD'):
                self.assertEqual(prompt(row,'V0'), prompt(row,g))
            self.assertEqual(prompt(row,'T'),prompt(row,'H'))
            self.assertEqual(GROUPS['VD']['image'],GROUPS['H']['image'])

    def test_pair_overlay_geometry_identical_without_side_labels(self):
        rows = select(read_jsonl(DATA),'dev')
        for body,screen in zip(rows[::2],rows[1::2]):
            self.assertEqual(body['pair_id'],screen['pair_id'])
            for g in 'BCD':
                self.assertEqual(model_input(body,g)['observations'],model_input(screen,g)['observations'])

    def test_raster_locations_and_unmarked_pixels_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder)/'source.png', Path(folder)/'target.png'
            Image.new('RGB',(128,128),(90,90,90)).save(source)
            observations = dict(target_box=[20,20,40,40], subject_box=[10,10,110,110],
                                anonymous_anchors=[[30,60],[90,60]])
            render(source,observations,target)
            image=np.array(Image.open(target))
            self.assertEqual(image.shape,(128,128,3))
            self.assertEqual(image[20,20].tolist(),STYLE['target'])
            self.assertEqual(image[10,10].tolist(),STYLE['subject'])
            self.assertEqual(image[60,30].tolist(),STYLE['anchor'])
            self.assertEqual(image[60,90].tolist(),STYLE['anchor'])
            for y,x in ((0,0),(30,30),(80,80),(127,127)):
                self.assertEqual(image[y,x].tolist(),[90,90,90])
            # Restrict every changed pixel to the boxes' outlines or point disks.
            allowed=np.zeros((128,128),dtype=bool)
            for x1,y1,x2,y2 in (observations['target_box'],observations['subject_box']):
                allowed[y1:y1+2,x1:x2+1]=True
                allowed[y2-1:y2+1,x1:x2+1]=True
                allowed[y1:y2+1,x1:x1+2]=True
                allowed[y1:y2+1,x2-1:x2+1]=True
            for x,y in observations['anonymous_anchors']:
                allowed[y-3:y+4,x-3:x+4]=True
            changed=np.any(image != 90,axis=2)
            self.assertFalse(np.any(changed & ~allowed))
            self.assertLess(changed.mean(),.1)

    def test_render_deterministic_empty_observations_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source.png'
            Image.new('RGB',(47,61),(12,34,56)).save(source)
            a,b=Path(folder)/'a.png',Path(folder)/'b.png'
            render(source,{},a)
            render(source,{},b)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            np.testing.assert_array_equal(np.array(Image.open(source)),np.array(Image.open(a)))


if __name__ == '__main__':
    unittest.main()
