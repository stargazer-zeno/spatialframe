"""Exercise transitive source grouping, protected representatives and frozen order.

Run with unittest discovery; synthetic source IDs only, no model or NAS writes.
"""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('source_merge',Path(__file__).parents[1]/'scripts/annotation/merge_pipeline_1k_sources.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class SourceMergeTests(unittest.TestCase):
    def setUp(self):
        self.d={s:dict(candidate_rank=i) for i,s in enumerate('abcd')}
        self.old=[dict(source_group='old_group',members=['a','b'])]
        self.labels={s:dict(status='verified',body_identity=side) for s,side in [('b','right'),('c','left'),('d','left')]}

    def test_transitive_links_do_not_choose_desired_side(self):
        g=m.merge_groups(self.d,self.old,[('b','c'),('c','d')],self.labels,{'b'})
        self.assertEqual(len(g),1)
        self.assertEqual(g[0]['source_group'],'old_group')
        self.assertEqual(g[0]['retained_label_valid_source'],'b')
        self.assertEqual(g[0]['other_label_valid_reserves'],['c','d'])

    def test_existing_representatives_never_silently_replaced(self):
        with self.assertRaises(ValueError):m.merge_groups(self.d,self.old,[('b','c')],self.labels,{'b','c'})
        with self.assertRaises(ValueError):m.merge_groups(self.d,self.old,[('b','c')],self.labels,{'c'})

    def test_unknown_link_and_unreviewed_component(self):
        with self.assertRaises(ValueError):m.merge_groups(self.d,self.old,[('a','missing')],self.labels,set())
        g=m.merge_groups(self.d,self.old,[],{},set())
        self.assertTrue(all(x['label_review_required'] for x in g))
        self.assertTrue(all(x['retained_label_valid_source'] is None for x in g))
