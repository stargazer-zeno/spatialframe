"""Offline S1 regressions using known pose geometry, public questions and synthetic observations."""
import math
import unittest

from mirrorframe.orient_3d_local import fuse_pose_orientation


class FusionTests(unittest.TestCase):
    def fuse(self, angle, dx, noise):
        points = {}
        for joint in ('hip', 'shoulder'):
            points['left_'+joint] = dict(x=dx/2, z=30., score=.94)
            points['right_'+joint] = dict(x=-dx/2, z=30.2, score=.91)
        oa = dict(mu_oa=math.radians(angle), kappa_oa=50., sigma_theta_oa=.14)
        return fuse_pose_orientation(oa, points, 'human', noise)

    def test_frontal_depth_noise(self):
        for noise in (.255, None):
            self.assertGreater(math.cos(self.fuse(14, .35, noise)['mu_fuse']), .9)

    def test_antipodal_high_concentration(self):
        for angle, dx, sign in [(185, .35, 1), (5, -.35, -1)]:
            self.assertGreater(sign*math.cos(self.fuse(angle, dx, .255)['mu_fuse']), .9)
