"""Test strict raw parsing, label-only grouping and pair migration counting.

Usage: unittest discovery; synthetic pairs exercise invalid coverage and double
wrong relation consistency without reading or changing experiment artifacts.
"""
import unittest
from mirrorframe.identity_diagnosis import parse, label_groups, score, compare, bootstrap, unique


def pair(pid, body='left', screen='right', split='dev'):
    return [dict(sample_id=pid+'_'+f,pair_id=pid,source_group=pid,frame=f,semantic_answer=a,body_identity=body,split=split) for f,a in [('body',body),('screen',screen)]]


class DiagnosisTests(unittest.TestCase):
    def test_strict_parser(self):
        self.assertEqual(parse('{"semantic_answer":"left"}'), 'left')
        self.assertEqual(parse('{"semantic_answer":"unknown"}'), 'unknown')
        for raw in ['[["semantic_answer","left"]]', '{"semantic_answer":"left","semantic_answer":"left"}', '```json\n{"semantic_answer":"left"}\n```', '{"semantic_answer":"left","extra":1}', 'null', '{"semantic_answer":true}']:
            self.assertIsNone(parse(raw))

    def test_label_groups_and_no_train(self):
        result=label_groups(pair('train',split='train')+pair('opposite')+pair('same',screen='left'),pair('cal',split='train')+pair('new'))
        self.assertEqual(len(result['subsets']['dev']),6)
        self.assertEqual(len(result['subsets']['dev/same']),2)
        self.assertEqual(len(result['subsets']['calibration']),2)
        self.assertTrue(all(not r['sample_id'].startswith('train') for r in result['records']))

    def test_bad_pairs_and_duplicates(self):
        with self.assertRaises(ValueError):label_groups(pair('x')[:1],[])
        with self.assertRaises(ValueError):unique(pair('x')+pair('x'))
        bad=pair('x');bad[1]['body_identity']='right'
        with self.assertRaises(ValueError):label_groups(bad,[])

    def test_double_wrong_not_correct(self):
        gold=pair('x');answers={'x_body':'right','x_screen':'left'}
        m=score(gold,answers)
        self.assertEqual(m['pair_correct'],0)
        self.assertEqual(m['pair_states'],{'both_wrong':1})
        self.assertEqual(m['relation_consistent_but_both_wrong'],1)

    def test_migration_and_denominators(self):
        gold=pair('x')+pair('y',screen='left')
        before={'x_body':'right','x_screen':'left','y_body':'left','y_screen':'left'}
        after={'x_body':'left','x_screen':'right','y_body':'left','y_screen':None}
        m=compare(gold,before,after)
        self.assertEqual(len(m['corrections']),2);self.assertEqual(len(m['harms']),1)
        self.assertEqual(m['question_delta'],.25);self.assertEqual(m['pair_delta'],0)
        self.assertEqual(m['pair_migration']['both_wrong']['both_correct'],1)
        self.assertEqual(m['pair_migration']['both_correct']['body_only'],1)
        self.assertEqual(sum(sum(r.values()) for r in m['pair_migration'].values()),2)
        self.assertEqual(score(gold,after)['format_failures'],1)

    def test_source_cluster_ratio(self):
        self.assertEqual(bootstrap({'s':[2,4]}),[.5,.5])
        self.assertIsNone(bootstrap({}))
        self.assertEqual(bootstrap({'a':[1,2],'b':[-1,4]}),bootstrap({'b':[-1,4],'a':[1,2]}))


if __name__=='__main__':unittest.main()
