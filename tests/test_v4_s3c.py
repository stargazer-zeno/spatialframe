"""Exercise S3c tools and score boundaries via unittest discovery.

Run on synthetic boxes, views and small images without weights or benchmarks.
Check direction, masking, missing states, pairing and artifact rejection.
"""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from mirrorframe import plane_tools_v4 as pt
from mirrorframe import metric_tools_v4 as mt
from v4_s3c_natural import filter_cache
from v4_s3c_score import reference, pairs, answer, verify, metrics
from v4_s3_population import write
from v4_s3_replay import SCOPE_SHA


def request(view='camera', rel='in front of'):
    return pt.parse(f"From the {view}’s viewpoint, is the basketball {rel} the chair?")


class Plane(unittest.TestCase):
    def setUp(self):
        self.obs = dict(ball=[72, 68, 10, 10], anchor=[40, 40, 20, 20],
                        person=[0, 25, 10, 30], angles=[270, 0], size=[100, 100])

    def test_explicit_tools(self):
        self.assertEqual(request().tools, ['ball_and_object'])
        self.assertIn('orientation', request('chair').tools)
        self.assertIn('observer', request('woman').tools)
        with self.assertRaises(ValueError):
            request('tree').tools
        with self.assertRaises(ValueError):
            pt.parse('Is the ball on the left?')

    def test_intrinsic_and_observer_front(self):
        for view, expected in [('chair', 'Yes'), ('woman', 'No'), ('camera', 'Yes')]:
            self.assertEqual(pt.decide(request(view), self.obs, 'continuous')['answer'], expected)
            self.assertEqual(pt.decide(request(view), self.obs, 'camera_only')['answer'], 'Yes')
        self.assertEqual(pt.decide(request('chair'), self.obs, 'reverse')['answer'], 'No')

    def test_intrinsic_right(self):
        r = request('chair', 'to the right of')
        self.assertEqual(pt.decide(r, self.obs, 'continuous')['answer'], 'Yes')
        self.assertEqual(pt.decide(r, dict(self.obs, angles=[90, 0]), 'continuous')['answer'], 'No')

    def test_missing_data(self):
        for field, view in [('person', 'woman'), ('angles', 'chair'), ('anchor', 'camera')]:
            self.assertIsNone(pt.decide(request(view), dict(self.obs, **{field: None}), 'continuous'))
        self.assertIsNone(pt.lateral_sign(0, 90))

    def test_sphere_binding(self):
        im = np.zeros((60, 60, 3), dtype='uint8')
        im[15:25, 5:15, 0] = 255
        im[15:25, 40:50, 2] = 255
        r = pt.parse("From the camera's viewpoint, is the red sphere to the left of the blue sphere?")
        obs = pt.observe(im, r.target, r.anchor)
        self.assertEqual(pt.decide(r, obs, 'continuous')['answer'], 'Yes')
        self.assertIsNone(obs['person'])

    def test_english_convention(self):
        row = dict(rotation_deg=0, release='comfort_car_ref_facing_left')
        self.assertEqual(reference(request(), row), ('No', False))
        self.assertEqual(reference(request('camera', 'to the left of'), row), ('Yes', False))
        self.assertEqual(reference(request('chair'), row), ('No', True))
        self.assertEqual(reference(request('chair'), dict(row, rotation_deg=90)), ('Yes', False))
        self.assertEqual(reference(request('woman'), dict(row, rotation_deg=90)), ('Yes', False))


class Natural(unittest.TestCase):
    def test_unordered_language(self):
        q = 'Where is the dog (annotated by the red box) located with respect to the cat?'
        for vocab in [('left', 'right'), ('right', 'left')]:
            self.assertEqual(mt.parse(q, vocab), mt.Query('direction', ('dog', 'cat'), 'x', True))
        self.assertEqual(mt.parse('What?', ()).tool, 'unsupported')

    def test_color_depth(self):
        im = np.zeros((60, 100, 3), dtype='uint8')
        cv2.rectangle(im, (8, 8), (38, 38), (255, 0, 0), 2)
        cv2.rectangle(im, (68, 8), (88, 28), (0, 0, 255), 2)
        z = np.ones((60, 100))
        z[:, :50] = 4
        q = mt.Query('depth', ('one', 'two'))
        self.assertEqual(mt.ranges(q, im, z, 80), ('two', 'one', 'range'))
        self.assertEqual(mt.ranges(q, im, z, 0), (None, 'one', 'missing_depth'))
        self.assertEqual(mt.ranges(q, im*0, z, 80), (None, None, 'missing_color'))

    def test_unproject(self):
        z = np.ones((10, 20))*2
        np.testing.assert_allclose(mt.metric([10, 3, 14, 7], z, 4), [1, 0, 2])
        self.assertIsNone(mt.metric([10, 3, 14, 7], z*0, 4))
        self.assertIsNone(mt.choose(['one','two'], [1,1]))

    def test_prune_cache_and_missing_heading(self):
        objs = [dict(box=[x, 3, x+2, 8], score=1., p=[x, 0, 1], legacy='private') for x in [0, 10, 20]]
        cache = dict(detections=dict(cat=[0], dog=[1], tree=[2]), size=[32, 32], objects=objs)
        q = mt.parse('Is the cat facing the dog?', ())
        filtered = filter_cache(cache, q.nouns)
        self.assertEqual(set(filtered['detections']), {'cat','dog'})
        self.assertNotIn('legacy', filtered['objects'][0])
        self.assertEqual(len(filtered['objects']), 2)
        self.assertEqual(mt.predicate(q, filtered)[2], 'missing_heading')
        self.assertEqual(mt.predicate(mt.parse('Is the dog right of the cat?', ()), filtered)[0], 'yes')

    def test_blank_motion(self):
        self.assertEqual(mt.motion([np.zeros((80, 120, 3), dtype='uint8')]*2)[2], 'no_keypoints')


class Audit(unittest.TestCase):
    def test_gold_order_and_unavailable(self):
        self.assertEqual(answer(dict(options=['No','Yes']), 'yes'), 1)
        self.assertEqual(answer(dict(options=['Yes','No']), 'yes'), 0)
        self.assertEqual(metrics(np.array([0, -1]), np.array([0, 1]))['accuracy'], 50.)

    def test_pair_joint_vs_transition(self):
        r = pairs(*map(np.array, [[1, 0, -1], [0, 0, -1], [0, 0, 1], [1, 0, 1]]))
        self.assertEqual(r['change'], dict(n=1, both=0, transition=1))
        self.assertEqual(r['keep'], dict(n=2, both=1, transition=1))

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            digest = write(p/'predictions.json', {'a': {}})
            pin = write(p/'protocol.json', dict(scope=SCOPE_SHA, n=1, code={}))
            write(p/'seal.json', dict(protocol=pin, files={'predictions.json': digest}))
            verify(p, ['a'])
            with self.assertRaises(ValueError):
                verify(p, ['b'])
            (p/'predictions.json').write_text('{}')
            with self.assertRaises(ValueError):
                verify(p, ['a'])


class Parallax(unittest.TestCase):
    def test_common_rotation_offset(self):
        from v4_s3c_parallax import contrast, semantic
        depths = np.array([1, 1, 2, 2, 4, 4])
        flow = 50. - 10./depths
        self.assertEqual(semantic(contrast(flow, depths)), 'right')
        self.assertEqual(semantic(contrast(-flow, depths)), 'left')
        self.assertEqual(contrast(flow, depths), contrast(flow-50., depths))

    def test_no_parallax(self):
        from v4_s3c_parallax import contrast, semantic
        z = np.arange(1., 10.)
        self.assertIsNone(semantic(contrast(np.ones_like(z), z)))
        self.assertIsNone(contrast(z, np.ones_like(z)))
        self.assertIsNone(contrast(z[:5], z[:5]))
