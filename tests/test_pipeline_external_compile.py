"""Check external quota ordering and reject corrupted or ambiguous review evidence.

Run with unittest discovery; uses temporary images and no model inference.
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from mirrorframe.io import sha256

spec=importlib.util.spec_from_file_location('external_compile',Path(__file__).parents[1]/'scripts/annotation/compile_pipeline_1k_external.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class ExternalCompileTests(unittest.TestCase):
    def test_quota_and_frozen_rank_resume(self):
        d={'a':{'body_identity':'left'},'b':{'body_identity':'left'},'c':{'body_identity':'right'}}
        images={'a':{'candidate_rank':2},'b':{'candidate_rank':1},'c':{'candidate_rank':3}}
        self.assertEqual(m.choose_sources(d,images,d,set(),{'upper/left':249,'upper/right':250}),['b'])
        self.assertEqual(m.choose_sources(d,images,d,{'b'},{'upper/left':249,'upper/right':250}),['a'])
        self.assertEqual(m.choose_sources(d,images,d,{'a','b'},{'upper/left':250,'upper/right':250}),[])

    def test_hash_geometry_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'image.png';Image.new('RGB',(100,100),'white').save(p)
            im=dict(path=str(p),sha256=sha256(p),width=100,height=100)
            d=dict(status='verified',human_review=None,evidence_verified=False,review_image=str(p),review_image_sha256=sha256(p),image_sha256=sha256(p),owner_box=[0,0,100,100],target_box=[5,30,15,40],keypoints={'left_shoulder':[40,20],'right_shoulder':[60,20]},body_identity='left',screen_identity='left',pair_questions={'body':'body question','screen':'screen question'})
            self.assertEqual(m.validate_label(d,im),'left')
            for changed in [dict(screen_identity='right'),dict(target_box=[45,30,55,40]),dict(human_review={'invented':True}),dict(image_sha256='wrong'),dict(keypoints={'left_shoulder':None,'right_shoulder':[60,20]})]:
                with self.assertRaises(ValueError):m.validate_label(dict(d,**changed),im)
