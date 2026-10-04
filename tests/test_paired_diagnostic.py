"""Test diagnostic input isolation, anchors, split selection and strict outputs.

Usage: unittest discovery. Uses synthetic records and accepted pair structure;
outputs assertions, with no model load or modification of accepted annotations.
"""
import copy
import unittest
from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA, anchors, model_input, parse, prompt, select


class PairedDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.row = read_jsonl(DATA)[0]

    def test_allowlist_and_metadata_invariance(self):
        for group in 'ABCD':
            before = prompt(model_input(self.row, group))
            modified = copy.deepcopy(self.row)
            for key in ('semantic_answer', 'body_identity', 'machine', 'image',
                        'sample_id', 'pair_id', 'source_group', 'protocol', 'label_origin'):
                modified[key] = 'SECRET_GOLD_OR_METADATA'
            modified['human_review']['reviewer_id'] = 'SECRET_REVIEWER'
            modified['human_review'] = {'secret': 'SECRET_PAIRED_QUESTION'}
            self.assertEqual(before, prompt(model_input(modified, group)))
            self.assertNotIn('SECRET', before)
            self.assertNotIn('left_shoulder', before)
            self.assertNotIn('right_shoulder', before)
        self.assertEqual(model_input(self.row, 'A')['observations'], {})
        self.assertEqual(set(model_input(self.row, 'B')['observations']), {'target_box'})
        self.assertEqual(set(model_input(self.row, 'C')['observations']), {'target_box', 'subject_box'})

    def test_anonymous_geometric_sort_and_missing_anchor(self):
        row = copy.deepcopy(self.row)
        row['keypoints']['left_shoulder'] = [20, 5]
        row['keypoints']['right_shoulder'] = [2, 9]
        self.assertEqual(anchors(row), [[2, 9], [20, 5]])
        row['keypoints']['right_shoulder'] = None
        with self.assertRaises(ValueError):
            anchors(row)

    def test_strict_output_no_gold_repair(self):
        for text in ('{}', '[]', '{"semantic_answer":"A"}',
                     '```json\n{"semantic_answer":"left"}\n```',
                     '{"semantic_answer":"left","reason":"extra"}',
                     '{"semantic_answer":"left","semantic_answer":"right"}', 'garbage'):
            answer, reason = parse(text)
            self.assertIsNone(answer)
            self.assertTrue(reason.startswith('invalid_response:'))
        self.assertEqual(parse('{"semantic_answer":"unknown"}'), ('unknown', None))

    def test_smoke_selection_and_dev_pairs(self):
        rows = read_jsonl(DATA)
        smoke = select(list(reversed(rows)), 'smoke')
        self.assertEqual(len(smoke), 4)
        expected = sorted({r['pair_id'] for r in rows if r['split'] == 'train'})[:2]
        self.assertEqual(sorted({r['pair_id'] for r in smoke}), expected)
        dev = select(rows, 'dev')
        self.assertEqual(len(dev), 64)
        self.assertEqual(len({r['pair_id'] for r in dev}), 32)

    def test_current_question_anchor_family(self):
        for row in read_jsonl(DATA):
            old_screen = row['human_review']['confirmed_fields']['pair_questions']['screen']
            joint = 'shoulder' if '双肩' in old_screen else 'hip'
            expected = sorted([row['keypoints'][f'{s}_{joint}'] for s in ('left','right')])
            isolated = {k:v for k,v in row.items() if k not in ('human_review','machine')}
            self.assertEqual(anchors(isolated), expected)

    def test_validation_rejects_broken_pair_and_source_overlap(self):
        from mirrorframe.paired_diagnostic import validate
        rows = read_jsonl(DATA)
        with self.assertRaisesRegex(ValueError, 'incomplete pair'):
            validate(rows[:-1])
        changed = copy.deepcopy(rows)
        changed[0]['source_group'] = next(r['source_group'] for r in rows if r['split']=='dev')
        changed[1]['source_group'] = changed[0]['source_group']
        with self.assertRaisesRegex(ValueError, 'source split overlap'):
            validate(changed)
        changed = copy.deepcopy(rows)
        changed[0]['frame']='screen'
        with self.assertRaisesRegex(ValueError, 'incomplete pair'):
            validate(changed)


if __name__ == '__main__':
    unittest.main()

class DiagnosticScoringTests(unittest.TestCase):
    def setUp(self):
        self.gold = [dict(sample_id='b',pair_id='p',frame='body',source_group='s',semantic_answer='left'),
                     dict(sample_id='s',pair_id='p',frame='screen',source_group='s',semantic_answer='right')]

    def test_raw_scoring_and_missing_unknown_failures(self):
        from mirrorframe.paired_report import score
        cases = [None, dict(raw={'text':'{}'}), dict(raw={'text':'{"semantic_answer":"unknown"}'}),
                 dict(reason='inference_failure: OOM')]
        for case in cases:
            predictions = [] if case is None else [dict(case,sample_id='b',semantic_answer='left')]
            metrics, _ = score(self.gold,predictions)
            self.assertEqual(metrics['accuracy'],0)
            self.assertEqual(metrics['pair_accuracy'],0)
            self.assertEqual(metrics['coverage'],0)
        predictions = [dict(sample_id='b',raw={'text':'{"semantic_answer":"left"}'}),
                       dict(sample_id='s',raw={'text':'{"semantic_answer":"right"}'})]
        metrics,_ = score(self.gold,predictions)
        self.assertEqual(metrics['pair_accuracy'],1)
        self.assertEqual(metrics['accuracy_ci95'],[1,1])

    def test_duplicate_extra_and_incomplete_pair_rejected(self):
        from mirrorframe.paired_report import score
        for predictions in ([dict(sample_id='extra')], [dict(sample_id='b'),dict(sample_id='b')]):
            with self.assertRaises(ValueError):
                score(self.gold,predictions)
        with self.assertRaises(ValueError):
            score(self.gold[:1],[])

    def test_transition_counts(self):
        from mirrorframe.paired_report import transitions
        before = [dict(sample_id='b',correct=0),dict(sample_id='s',correct=1)]
        after = [dict(sample_id='b',correct=1),dict(sample_id='s',correct=0)]
        result=transitions(self.gold,before,after)
        self.assertEqual(result['wrong_to_right'],1)
        self.assertEqual(result['right_to_wrong'],1)
        self.assertEqual(result['net_change_ci95'],[0,0])


class DiagnosticReviewTests(unittest.TestCase):
    def test_package_and_image_links(self):
        import json
        import tempfile
        from pathlib import Path
        from html.parser import HTMLParser
        from urllib.parse import unquote
        from mirrorframe.io import write_json, write_jsonl, sha256
        from mirrorframe.paired_diagnostic import CONFIG, INSTRUCTION, model_input
        from mirrorframe.paired_report import build
        gold = select(read_jsonl(DATA), 'dev')
        class Images(HTMLParser):
            def __init__(self):
                super().__init__()
                self.paths = []
            def handle_starttag(self, tag, attrs):
                if tag == 'img':
                    self.paths.append(dict(attrs)['src'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            for group in 'ABCD':
                run = root/group
                run.mkdir()
                config = dict(CONFIG, group=group, split='dev', instruction=INSTRUCTION,
                              data_sha256=sha256(DATA), model='synthetic_test_fixture',
                              provenance=dict(model_metadata_sha256={},weight_files=[],
                                              source_sha256={},packages={}))
                write_json(run/'config.json', config)
                write_json(run/'status.json', dict(status='complete',records=64))
                write_jsonl(run/'predictions.jsonl', [dict(sample_id=r['sample_id'],
                    model_input=model_input(r,group), reason='inference_failure: synthetic fixture') for r in gold])
                paths.append(run)
            output = root/'review'
            build(paths,output)
            page = Images()
            page.feed((output/'review.html').read_text())
            self.assertEqual(len(page.paths),64)
            self.assertTrue(all((output/unquote(url)).resolve().is_file() for url in page.paths))
            metrics = json.loads((output/'metrics.json').read_text())
            self.assertEqual(metrics['groups']['A']['status_counts']['inference_failure'],64)
            self.assertEqual(metrics['groups']['A']['accuracy'],0)
            self.assertTrue((output/'report_zh.md').is_file())
