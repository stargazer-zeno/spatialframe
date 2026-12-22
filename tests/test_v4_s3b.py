"""Test S3b answer mapping, controller ports, scoring and provenance boundaries.

Use unittest discovery with src:scripts on PYTHONPATH. Synthetic scenes and
the pinned author demo check interface semantics without loading the models.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from v4_s3_replay import parse
from v4_s3b_run import example, records, run
from v4_s3b_runtime import archive, definitions
from v4_s3b_score import decisions, geometric_answer, interpret, read_traces, summarize

ROOT = Path(os.environ.get('SYMPL_ROOT', '/root/nas/model/sympl_v1'))


def scene():
    return dict(names=['bus', 'sign', 'dog'], viewer='bus', category='facing',
                scene=dict(dog=dict(position=[-1., 0., 6.]), sign=dict(position=[.2, 0., 1.]),
                           bus=dict(position=[0., 0., 4.], orientation=[0., 0., -1.])))


class ScoringTests(unittest.TestCase):
    def test_same_scene(self):
        r = scene()
        self.assertEqual(geometric_answer(r), 'sign')
        r['names'].reverse()
        self.assertEqual(geometric_answer(r), 'sign')
        r['scene']['bus']['orientation'] = [0., 0., 1.]
        self.assertEqual(geometric_answer(r), 'dog')

    def test_degenerate(self):
        r = scene()
        r['scene']['sign']['position'] = [0., 0., 4.]
        self.assertIsNone(geometric_answer(r))
        r['scene']['bus']['orientation'] = [0., 1., 0.]
        self.assertIsNone(geometric_answer(r))
        self.assertIsNone(geometric_answer({}))

    def test_answer_domain(self):
        self.assertEqual(interpret('visibility', [], 'Not'), 1)
        self.assertEqual(interpret('visibility', [], 'Yes, Visible'), 0)
        self.assertIsNone(interpret('visibility', [], 'Left'))
        self.assertEqual(interpret('left_right', [], 'Right'), 1)
        self.assertIsNone(interpret('facing', ['bus', 'dog'], 'red'))
        self.assertIsNone(interpret('facing', ['dog', 'the dog'], 'dog'))
        self.assertEqual(interpret('facing', ['bus', 'dog'], 'The dog'), 1)

    def test_missing_layout_not_answer(self):
        q = 'Which object is the bus facing towards, the dog or the sign?'
        r = scene()
        r.update(calls=[], colors={'sign': 'red'}, seconds=1., answer='sign')
        with self.assertRaises(ValueError):
            decisions(r, q)
        r['calls'] = [dict(images=[{}])]
        self.assertEqual(decisions(r, q)['analytic'], 1)
        self.assertEqual(decisions(r, q)['sympl'], 1)

    def test_full_denominator(self):
        ids = ['i', 'j', 'k']
        d = {i: dict(seconds=1., calls=2, status='answered', sympl=a, analytic=b)
             for i, a, b in zip(ids, [1, None, 1], [1, None, 0])}
        d['j']['status'] = 'pipeline_failure'
        report = summarize(ids, d, {i: dict(group='g') for i in ids}, dict.fromkeys(ids, 1))
        self.assertEqual(report['n'], 3)
        self.assertEqual(report['common_n'], 2)
        self.assertEqual(report['sympl_correct'], 2)
        self.assertEqual(report['analytic_correct'], 1)
        self.assertEqual(report['status']['pipeline_failure'], 1)
        self.assertEqual(report['vlm_calls'], 6)

    def test_demo_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'seal.json').write_text(json.dumps(dict(scope=None, device='cpu', n=1)))
            with self.assertRaises(ValueError):
                read_traces(p, {}, {})

    def test_no_unallocated_benchmark(self):
        with patch.dict(os.environ, {'GPUQ_JOB_ID': ''}):
            with self.assertRaises(RuntimeError):
                run(None, None, Path('not-read'))

    def test_reject_incomplete_population(self):
        with patch('v4_s3b_run.inputs', return_value={}) as fetch:
            with self.assertRaises(ValueError):
                next(records(None, Path('not-read')))
            self.assertEqual([c.args[-1] for c in fetch.call_args_list],
                             ['index.json', 'sympl_prompts.json'])

    def test_missing_upstream_function(self):
        with self.assertRaises(ValueError):
            definitions('def f(): return 1', 'file.py', 'f g', {})


@unittest.skipUnless((ROOT/'repos/SymPL.zip').exists(), 'requires pinned source cache')
class AuthorTests(unittest.TestCase):
    def test_author_example(self):
        import io
        raw, q = example(ROOT)
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual(im.size, (500, 375))
        self.assertEqual(parse(q)[0], 'left_right')

    def test_pinned_detection_port(self):
        import ast
        from v4_s3_assets import SOURCES
        with archive(ROOT, 'SymPL') as z:
            path = 'SymPL-'+SOURCES['SymPL'][1]+'/sympl/vision_modules/detection.py'
            lines = z.read(path).decode().splitlines(keepends=True)
        with self.assertRaises(SyntaxError):
            ast.parse(''.join(lines))
        self.assertEqual(lines[366].strip(), "'"*3)
        lines[366] = '\n'
        env = {}
        definitions(''.join(lines), path, 'DetectionModule', env)
        self.assertTrue(callable(env['DetectionModule'].run_detection_refinement))
