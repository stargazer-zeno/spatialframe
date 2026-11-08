"""Verify source component and train-only cohort distinctions for top-up compilation.

Run via unittest discovery; uses synthetic source IDs without filesystem mutation.
"""
import importlib.util
from pathlib import Path
import sys
import unittest
scripts=Path(__file__).parents[1]/'scripts/annotation'
sys.path.insert(0,str(scripts))
try:
    spec=importlib.util.spec_from_file_location('topup_merge',scripts/'merge_pipeline_1k_topup.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
finally:
    sys.path.pop(0)

class TopupCohortTests(unittest.TestCase):
    def test_cohorts_expand_components_without_removing_representatives(self):
        d={s:dict(candidate_rank=i) for i,s in enumerate('abcd')}
        labels={s:dict(status='verified') for s in d}
        groups=m.merge_groups(d,[],[('a','b')],labels,set())
        aliases={s:g['source_group'] for g in groups for s in g['members']}
        c=m.merge_cohorts(d,aliases,[],[('b','c'),('c','d')])
        self.assertEqual(len(groups),3)
        self.assertEqual(c,[dict(cohort_id='cohort_topup_a',members=list('abcd'),allowed_split='train')])

    def test_old_cohort_id_preserved_and_conflicts_rejected(self):
        d={s:dict(candidate_rank=i) for i,s in enumerate('abc')};aliases={s:s for s in d}
        old=[dict(cohort_id='old',members=['a'],allowed_split='train')]
        self.assertEqual(m.merge_cohorts(d,aliases,old,[('a','b')])[0]['cohort_id'],'old')
        old.append(dict(cohort_id='other',members=['c'],allowed_split='train'))
        with self.assertRaises(ValueError):m.merge_cohorts(d,aliases,old,[('a','c')])
