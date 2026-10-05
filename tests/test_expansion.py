"""Exercise source-safe expansion selection without models or real data mutation.

Usage: unittest discovery. Synthetic manifests test excluded pilot/near-duplicate
sources, split/stratum quotas and deterministic reserves; pixels test flip hashes.
Synthetic supervision records also test sample binding and pending provenance.
"""
import unittest
import importlib.util
import tempfile
from pathlib import Path
from unittest.mock import patch
from mirrorframe.io import write_jsonl, read_jsonl
from PIL import Image, ImageOps
from mirrorframe.expansion import select_candidates, dhash


class ExpansionTests(unittest.TestCase):
    def fixtures(self):
        return [dict(sample_id=f'{split}_{part}_{i}',source_group=f'{split}_{part}_{i}',
                     image=f'human_{part}_limb{i}.jpg',split=split)
                for split in ['train','val','test'] for part in ['upper','lower'] for i in range(205)]

    def test_exclusions_quotas_and_reserve_are_deterministic(self):
        rows=self.fixtures();old={'train_upper_0','val_lower_0'};near={'train_upper_1','val_lower_1'}
        rows.append(dict(rows[0],sample_id='same_old_source',image='human_upper_limb_duplicate.jpg'))
        selected,reserve=select_candidates(rows,old,near)
        self.assertEqual(len(selected),440)
        self.assertEqual(sum(r['pilot_split']=='train' for r in selected),360)
        self.assertEqual(sum(r['pilot_split']=='dev' for r in selected),80)
        ids={r['sample_id'] for r in selected+reserve}
        self.assertFalse(ids&(old|near|{'same_old_source'}))
        self.assertTrue(all(r['split']!='test' for r in selected+reserve))
        self.assertFalse({r['sample_id'] for r in selected}&{r['sample_id'] for r in reserve})
        self.assertEqual((selected,reserve),select_candidates(list(reversed(rows)),old,near))

    def test_source_group_not_counted_as_multiple_samples(self):
        rows=self.fixtures();base=rows[3]
        rows.extend(dict(base,sample_id=f'extra{i}') for i in range(20))
        selected,reserve=select_candidates(rows,set(),set())
        all_rows=selected+reserve
        self.assertEqual(len({r['source_group'] for r in all_rows}),len(all_rows))

    def test_insufficient_safe_pool_rejected(self):
        with self.assertRaisesRegex(ValueError,'insufficient safe pool'):
            select_candidates(self.fixtures(),set(),{f'train_upper_{i}' for i in range(30)})

    def test_flip_fingerprint_is_pixel_based(self):
        im=Image.new('L',(9,8));im.putdata([255-x*20 for y in range(8) for x in range(9)])
        self.assertNotEqual(dhash(im),dhash(ImageOps.mirror(im)))
        self.assertEqual(dhash(im),dhash(ImageOps.mirror(ImageOps.mirror(im))))




class SupervisionTests(unittest.TestCase):
    def test_portable_review_page_contains_original_pixels_and_pending_rows(self):
        import base64
        from mirrorframe.assisted import PROTOCOL
        from mirrorframe.assisted_ui import build_ui
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);Image.new('RGB',(10,10)).save(root/'sample.png')
            packet=root/'packet.jsonl'
            write_jsonl(packet,[dict(sample_id='one',image='sample.png',packet_id='test',protocol=PROTOCOL,human_review=None)])
            build_ui(packet,root,root/'portable',embed_images=True)
            html=(root/'portable/index.html').read_text()
            self.assertIn('1张预标注审核',html)
            self.assertIn('data:image/png;base64,'+base64.b64encode((root/'sample.png').read_bytes()).decode(),html)
            self.assertIn('"human_review": null',html)

    def test_machine_packet_requires_all_visual_decisions_and_remains_pending(self):
        spec=importlib.util.spec_from_file_location('supervise_expansion','scripts/annotation/supervise_expansion.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir();images=root/'images';images.mkdir()
            Image.new('RGB',(100,100)).save(images/'sample.png')
            base=dict(sample_id='one',image='sample.png',question='Which hand is raised?',image_width=100,image_height=100,status='pending')
            write_jsonl(root/'blind_packet.jsonl',[base]);write_jsonl(root/'selection.jsonl',[dict(sample_id='one',part='human_upper_limb')])
            joints={k:dict(position=[40,40],score=.9) for k in module.JOINTS}
            write_jsonl(run/'predictions.jsonl',[dict(sample_id='one',poses=[dict(person_candidate=3,box=[10,10,90,90],keypoints=joints)])])
            path=root/'decisions.jsonl';write_jsonl(path,[])
            with patch.object(module,'ROOT',root),patch.object(module,'IMAGES',images),patch.object(module,'build_ui'):
                with self.assertRaisesRegex(ValueError,'every row'):module.packet(run,path)
                decision=dict(index=1,sample_id='one',owner_box=[.1,.1,.9,.9],target_box=[.2,.2,.3,.3],identity='left',
                              pose_candidate=3,visibility='visible',owner_description='人物',target_description='举起的手')
                write_jsonl(path,[dict(decision,sample_id='another-image')])
                with self.assertRaisesRegex(ValueError,'sample mismatch'):module.packet(run,path)
                self.assertFalse((root/'packet.jsonl').exists())
                write_jsonl(path,[dict(decision,clear_keypoints=['misspelled_joint'])])
                with self.assertRaisesRegex(ValueError,'unknown joint'):module.packet(run,path)
                self.assertFalse((root/'packet.jsonl').exists())
                write_jsonl(path,[decision]);summary=module.packet(run,path)
                row=read_jsonl(root/'packet.jsonl')[0]
                self.assertEqual(summary['human_reviewed'],0)
                self.assertIsNone(row['human_review']);self.assertFalse(row['pair_verified'])
                self.assertFalse(row['evidence_verified']);self.assertEqual(row['status'],'pending')
                self.assertEqual(row['target_box'],[20,20,30,30])
                self.assertNotIn('semantic_answer',row)


class PreannotationCategoryTests(unittest.TestCase):
    def test_wrist_and_knee_are_supported_without_filename_or_gold(self):
        spec=importlib.util.spec_from_file_location('preannotate_expansion','scripts/annotation/preannotate_expansion.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(module.category('Which wrist wears a bracelet?'),'wrist')
        self.assertEqual(module.category('Which knee is on the ground?'),'knee')
        self.assertEqual(module.category('Which hand holds a racket?'),'hand')
        self.assertEqual(module.category('Which foot is raised with knee bent?'),'foot')
        self.assertEqual(module.category('Which hand is on his knee?'),'hand')
        with self.assertRaises(ValueError):module.category('Which ear wears a ring?')


if __name__=='__main__':unittest.main()
