"""Exercise S0 geometry, circular inference and independent public/gold audit using offline fixtures."""
import io
import unittest

import numpy as np
from PIL import Image

from mirrorframe.depth_3d_local import project_box
from mirrorframe.orient_3d_local import circular_stats, fuse_pose_orientation
from v3_s0_recount import pixel_hash, validate


class S0Tests(unittest.TestCase):
    def test_background_and_axes(self):
        depth = np.full((21,21),50.)
        depth[4:17,4:17] = 2.
        result = project_box(depth,10,[0,0,21,21])
        np.testing.assert_allclose(result['p'],[0,0,2])
        self.assertEqual(result['sigma_p'][2],0)
        self.assertGreater(result['sigma_p'][0],0)
        np.testing.assert_allclose(result['cov_p'], np.diag(np.square(result['sigma_p'])))
        self.assertIsNone(project_box(depth,10,[25,0,30,2]))
        self.assertGreater(project_box(depth,10,[8,4,12,6])['p'][1],0)

    def test_angles_wrap(self):
        p = np.zeros(360)
        p[[359,1]] = .5
        out = circular_stats(p)
        self.assertAlmostEqual(np.cos(out['mu_oa']),1.)
        self.assertAlmostEqual(out['sigma_theta_oa'],np.sqrt(-2*np.log(np.cos(np.deg2rad(1)))))
        self.assertIsNone(circular_stats(np.ones(360))['mu_oa'])

    def test_pose_fallback_and_fusion(self):
        oa = dict(mu_oa=np.pi,kappa_oa=1.,sigma_theta_oa=1.)
        pts = {'left_shoulder':dict(x=1,z=2,score=.9),'right_shoulder':dict(x=0,z=2,score=.9)}
        self.assertEqual(fuse_pose_orientation(oa,pts,'car')['mu_fuse'],np.pi)
        fused = fuse_pose_orientation(oa,pts,'human')
        self.assertAlmostEqual(fused['kappa_fuse'],1 + 2*.9**2)
        self.assertAlmostEqual(fused['sigma_theta'], 1/np.sqrt(1 + 2*.9**2))
        self.assertEqual(fuse_pose_orientation(oa,{},'animal')['pose_joints'],0)

    def test_decoded_pixels(self):
        im = Image.new('RGB',(5,8),'red')
        def encode(fmt):
            stream = io.BytesIO()
            im.save(stream,format=fmt)
            return stream.getvalue()
        self.assertEqual(pixel_hash(encode('PNG')),pixel_hash(encode('BMP')))
        im = im.resize((8,5))
        a = pixel_hash(encode('PNG'))
        im = im.resize((5,8))
        self.assertNotEqual(a,pixel_hash(encode('PNG')))

    def test_public_schema_and_answer_range(self):
        row = dict(id='i',benchmark='BLINK',subset='s',question='q',source_group='g',image='p',
                   options=['left','right'],image_sha256='h',extra_images=[])
        gold = dict(id='i',answer_index=1)
        validate(row,gold)
        for bad in [dict(row,answer='left'),dict(row,extra_images=[dict(label='left')])]:
            with self.assertRaises(ValueError): validate(bad,gold)
        with self.assertRaises(ValueError): validate(row,dict(gold,answer_index=-1))
