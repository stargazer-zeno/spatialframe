"""Check pose observation isolation, missing joints and visual ablations.

Usage: unittest discovery. Inputs synthetic and accepted rows; outputs assertions,
without loading model weights or touching frozen experiment artifacts.
"""
import copy
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from mirrorframe.io import read_jsonl, sha256
from mirrorframe.paired_diagnostic import DATA
from mirrorframe import pose_diagnostic as p


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.row=next(r for r in read_jsonl(DATA) if r['sample_id']=='mq_1ba32801a4abd75c80a3_screen')

    def test_anonymous_side_swap_invariance(self):
        swapped=copy.deepcopy(self.row)
        swapped['keypoints']={('right_'+k[5:] if k.startswith('left_') else 'left_'+k[6:]):v
                              for k,v in self.row['keypoints'].items()}
        self.assertEqual(p.geometry(self.row),p.geometry(swapped))
        self.assertNotEqual(p.geometry(self.row,identity=True),p.geometry(swapped,identity=True))
        for g in ('N','GN'):
            self.assertEqual(p.prompt(self.row,g),p.prompt(swapped,g))
        with tempfile.TemporaryDirectory() as d:
            for g in ('P','S','F','G'):
                a,b=Path(d)/'a.png',Path(d)/'b.png'
                p.render(self.row,g,a);p.render(swapped,g,b)
                self.assertEqual(sha256(a),sha256(b))

    def test_metadata_and_gold_do_not_enter(self):
        poisoned=copy.deepcopy(self.row)
        for k in ('semantic_answer','body_identity','pair_id','sample_id','frame','human_review','source_group'):
            poisoned[k]='POISON'
        for g in p.GROUPS:
            self.assertEqual(p.prompt(self.row,g),p.prompt(poisoned,g))
            self.assertNotIn('POISON',p.prompt(poisoned,g))

    def test_missing_points_and_edges(self):
        pose=p.geometry(self.row)
        self.assertEqual(len(pose['joints']),5)
        self.assertNotIn('anatomical_side',str(pose))
        self.assertEqual(len(pose['edges']),4)
        self.assertEqual(sum(n['joint']=='wrist' for n in pose['joints']),1)
        bad=copy.deepcopy(self.row);bad['keypoints']['left_wrist']=[float('nan'),0]
        with self.assertRaises(ValueError):p.geometry(bad)

    def test_identical_prompt_controls_and_pair_images(self):
        for g in ('P','S','F','G','I'):
            self.assertEqual(p.prompt(self.row,'C'),p.prompt(self.row,g))
        self.assertEqual(p.prompt(self.row,'N'),p.prompt(self.row,'GN'))
        self.assertEqual(p.prompt(self.row,'VD'),p.baseline_prompt(self.row,'VD'))
        mate=next(r for r in read_jsonl(DATA) if r['pair_id']==self.row['pair_id'] and r['frame']=='body')
        self.assertEqual(p.family(self.row),p.family(mate))
        for g in ('P','S','F','G','I','VD'):
            with tempfile.TemporaryDirectory() as d:
                a,b=Path(d)/'a.png',Path(d)/'b.png'
                p.render(self.row,g,a);p.render(mate,g,b)
                self.assertEqual(sha256(a),sha256(b))
                with Image.open(a) as im: self.assertEqual(im.size,(640,480))

    def test_numeric_identity_is_explicit_only(self):
        self.assertNotIn('anatomical_side',p.model_input(self.row,'GN')['observations']['joints'][0])
        self.assertTrue(all('anatomical_side' in n for n in p.model_input(self.row,'IN')['observations']['joints']))
        for g in ('A','VD','C','P','S','F','G','I'):
            self.assertEqual(p.model_input(self.row,g)['observations'],{})

if __name__=='__main__': unittest.main()
