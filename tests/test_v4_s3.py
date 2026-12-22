"""S3 protocol, geometry and matching tests. Run via unittest discover.

Synthetic data cover order reversal, degeneracy, coverage accounting and
image controls. Also exercise upstream kernels when the NAS cache is present.
"""
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from v4_s3_binding import alternative, breakdown, duplicate
from v4_s3_layout import analytic, decode, load_kernels, render
from v4_s3_population import population, sympl_question
from v4_s3_replay import parse, select
from v4_s3_visual import grid, marked, upstream, color_prompt


ROOT = Path(os.getenv('SYMPL_ROOT', '/root/nas/model/sympl_v1'))


class ProtocolTests(unittest.TestCase):
    def test_population(self):
        row = dict(benchmark='COMFORT')
        for ambiguous, repeat, expected in [(False, False, 'COMFORT'), (True, False, None),
                                            (False, True, None), (True, True, None)]:
            self.assertEqual(population(row, dict(ambiguous_reference=ambiguous,
                                                  repeated_endpoint=repeat)), expected)
        self.assertEqual(population(dict(benchmark='3DSRBench'), dict(source='HSSD')), 'HSSD')
        for subset in ('train', 'dev'):
            self.assertIsNone(population(dict(benchmark='MirrorQA', subset=subset), {}))

    def test_visibility_rewrite(self):
        q = ("If I stand at the black dog's position facing where it is facing, "
             "is the ball in front of me or behind me?")
        self.assertEqual(parse(q), ('visibility', ('black dog', 'ball')))
        self.assertEqual(parse(q), parse(sympl_question(q)))
        self.assertTrue(sympl_question(q).endswith('ball visible or not?'))
        with self.assertRaises(ValueError):
            sympl_question('Is the ball in front of the dog?')

    def test_facing_from_text(self):
        q = 'Which object is the woman facing towards, the screen or the flower?'
        self.assertEqual(parse(q), ('facing', ('woman', 'screen', 'flower')))
        self.assertIsNone(parse('The screen or flower?'))

    def test_coincident_labels(self):
        from v4_s3_visual import label_position
        labels = []
        for _ in range(3):
            x, y = label_position(0, 0, 24, (100, 100), labels)
            self.assertTrue(0 <= x <= 76 and 0 <= y <= 76)
            for u, v in labels:
                self.assertTrue(abs(x-u) >= 24 or abs(y-v) >= 24)
            labels.append((x, y))

    def test_box_order(self):
        img = Image.new('RGB', (160, 160), 'black')
        objects = [('dog', [90, 80, 120, 114]), ('bench', [4, 25, 54, 54])]
        x, legend = marked(img, objects)
        y, other = marked(img, objects[::-1])
        self.assertEqual(legend, other)
        self.assertEqual(x.tobytes(), y.tobytes())
        self.assertNotEqual(grid(img).tobytes(), img.tobytes())
        self.assertIsNone(img.getbbox())


class GeometryTests(unittest.TestCase):
    def test_axes(self):
        f = np.array([0., 0., -1.])
        pts = np.array([[0, 0, 4], [1, 0, 2], [-1, 0, 5]])
        for mode in ['left_right', 'visibility', 'facing']:
            p = pts if mode == 'facing' else pts[:2]
            self.assertEqual(analytic(mode, p, f), 0)
            self.assertEqual(analytic(mode, p, -f), 1)
        self.assertEqual(analytic('facing', pts[[0, 2, 1]], f), 1)

    def test_no_forced_answers(self):
        f = np.array([0., 0., -1.])
        pts = [[1., 0., 3.]] * 3
        self.assertTrue(duplicate(pts))
        self.assertIsNone(analytic('facing', pts, f))
        self.assertIsNone(analytic('left_right', pts[:2], f))
        for color in [True, False]:
            self.assertIsNone(decode('facing', [color, color]))
        self.assertEqual(decode('facing', [False, True]), 1)

    def test_colliding_boxes(self):
        cache = dict(objects=[dict(p=[x, 0, 1], box=[x, 0, x+100, 100], score=s)
                              for x, s in [(0, .8), (1, .9), (150, .5)]],
                     detections={'a': [0], 'b': [0, 1, 2]})
        self.assertEqual(select(cache, ('a', 'b')), (0, 1))
        self.assertEqual(alternative(cache, ('a', 'b')), (0, 2))
        cache['detections']['b'] = [0, 1]
        self.assertIsNone(alternative(cache, ('a', 'b')))

    def test_no_credit_for_unavailable(self):
        ids = ['a', 'b', 'c', 'd']
        evidence = {'a': dict(partition=0, continuous=1), 'b': dict(partition=1, continuous=1),
                    'c': dict(partition=0, continuous=None), 'd': dict(failure='missing')}
        report = breakdown(ids, {k: dict(group=k) for k in ids}, dict.fromkeys(ids, 0),
                           evidence, 'layout', {'c': dict(layout=True)})
        self.assertEqual(report['common']['n'], 2)
        self.assertEqual(report['common']['wins'], 1)
        self.assertEqual(report['layout_only_correct'], 1)
        self.assertEqual(report['common_fallback']['a_correct'], 2)
        self.assertEqual(report['common_fallback']['b_correct'], 1)
        self.assertEqual(report['common_fallback']['n'], 4)


@unittest.skipUnless((ROOT/'repos/SymPL.zip').exists() and (ROOT/'repos/pytorch3d.zip').exists(),
                     'requires pinned SymPL/PyTorch3D cache')
class UpstreamTests(unittest.TestCase):
    def test_synthetic_scene_and_prompts(self):
        k = load_kernels(ROOT)
        obs = [dict(p=[0, 0, 4], oa=dict(azimuth_deg=0, polar_deg=0)),
               dict(p=[1, 0, 2]), dict(p=[-1, 0, 5])]
        parser = upstream(ROOT, 'prompts').PromptParser(None)
        for mode in ['left_right', 'visibility', 'facing']:
            for answer in (0, 1):
                targets = obs[1:] if answer == 0 else obs[:0:-1]
                scene = [obs[0], *targets[:2 if mode == 'facing' else 1]]
                result, image = render(k, mode, scene, 500)
                self.assertEqual(result['partition'], answer)
                self.assertEqual(result['continuous'], answer)
                self.assertEqual(image.size, (512, 512))
                self.assertIn('red', color_prompt(parser, mode))
                self.assertEqual('blue' in color_prompt(parser, mode), mode == 'facing')

    def test_original_depth_kernel(self):
        try:
            import importlib.metadata
            importlib.metadata.version('open3d-cpu')
        except importlib.metadata.PackageNotFoundError:
            self.skipTest('requires isolated Open3D CPU wheel')
        from v4_s3_reproject import unprojector
        project = unprojector(ROOT)
        image = Image.new('RGB', (9, 9))
        depth = np.full((9, 9), 2., dtype=np.float32)
        K = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
        p = project(None, image, depth, [5, 5, 7, 7], K)
        np.testing.assert_allclose(p, [.4, .4, 2.], atol=1e-5)


class VisualScoreTests(unittest.TestCase):
    def test_color_and_native_answers_are_separate(self):
        from v4_s3_visual_score import interpret
        q = 'Which object is the woman facing towards, the red book or the blue umbrella?'
        self.assertEqual(interpret(q, 'raw', 'The blue umbrella.'), 1)
        self.assertIsNone(interpret(q, 'boxes', 'blue'))
        self.assertEqual(interpret(q, 'color', 'Blue.'), 1)
        self.assertEqual(interpret(q, 'color', 'red or blue'), 0)  # author precedence
        self.assertIsNone(interpret(q, 'color', 'unknown'))

    def test_visibility_negation(self):
        from v4_s3_visual_score import interpret
        q = "If I stand at the man's position facing where it is facing, is the dog visible or not?"
        self.assertEqual(interpret(q, 'grid', 'Not visible.'), 1)
        self.assertIsNone(interpret(q, 'raw', 'visible or not'))
        self.assertEqual(interpret(q, 'color', 'Yellow'), 0)
