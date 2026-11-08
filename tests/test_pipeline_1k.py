"""Check thousand-image reuse never launders later evaluation into training.

Run unittest discovery; synthetic identities exercise historical split precedence
and pending-label rejection without image/model resources.
"""
import unittest
from collections import Counter
from mirrorframe.pipeline_1k import eligible_reuse, pair_id, split_role, passed_review_groups, sha256_receipt, validate_pair, training_strata
from mirrorframe.pipeline_1k import reserve_existing_splits


class ThousandImageTests(unittest.TestCase):
    def test_isolation_preserves_splits_and_reserves_later_rows(self):
        candidates=[dict(sample_id=s,part='human_lower_limb') for s in ['reserve','old_train','old_final','removed']]
        decisions={c['sample_id']:dict(status='verified',body_identity='left') for c in candidates}
        counts=Counter()
        result=reserve_existing_splits(candidates,decisions,set(decisions),{'removed'},
            {'old_train':'train','old_final':'final','removed':'dev'},counts)
        self.assertEqual(result,{'old_train':'train','old_final':'final'})
        self.assertEqual(counts[('final','lower','left')],1)
        self.assertEqual(counts[('train','lower','left')],1)
        self.assertEqual(counts[('dev','lower','left')],0)

    def test_retained_over_quota_is_not_silently_reshuffled(self):
        with self.assertRaises(ValueError):
            reserve_existing_splits([dict(sample_id='x',part='upper')],
                {'x':dict(status='verified',body_identity='left')},{'x'},set(),{'x':'dev'},
                Counter({('dev','upper','left'):25}))

    def test_later_eval_overrides_old_train(self):
        row={'split':'old_train','pair_id':'p'}
        self.assertEqual(split_role(row,'endpoint'),'evaluation')
        self.assertEqual(split_role({'split':'new_eval'},'inputs'),'evaluation')
        self.assertEqual(split_role(row,'inputs'),'observed')
        self.assertEqual(split_role(dict(row,cohort='validation'),'selection'),'evaluation')

    def test_protected_pending_and_quota(self):
        rows=[];labels={}
        for i in range(255):
            r=dict(question_id=f'p{i}_body',pair_id=f'p{i}',frame='body',split='old_train',accepted=True,part='upper');rows.append(r)
            labels[r['question_id']]=dict(accepted=True,semantic_answer='left')
        labels['p1_body']['accepted']=False
        result=eligible_reuse(rows,labels,{'p0'})
        self.assertEqual(len(result),250)
        self.assertNotIn('p0',result);self.assertNotIn('p1',result)

    def test_frame_suffix_identity_only(self):
        self.assertEqual(pair_id({'question_id':'mq_x_body'}),'mq_x')
        self.assertEqual(pair_id({'pair_id':'mq_x','sample_id':'mq_other'}),'mq_x')

    def test_error_requires_whole_group_real_human_checks(self):
        groups=[dict(members=['a','b'],sampled_id='a')]
        decisions={'a':{'status':'verified'},'b':{'status':'verified'}}
        def check(s,kind='assistant',error=False):
            return dict(resolved=True,reviewer_kind=kind,reviewer_id='reviewer',significant_error=error,decision_sha256=sha256_receipt(decisions[s]))
        self.assertEqual(passed_review_groups(groups,{'a':check('a')},decisions),{'a','b'})
        self.assertEqual(passed_review_groups(groups,{'a':check('a',error=True),'b':check('b')},decisions),set())
        self.assertEqual(passed_review_groups(groups,{'a':check('a','human',True),'b':check('b','human')},decisions),{'a','b'})
        self.assertEqual(passed_review_groups(groups,{},decisions),set())

        self.assertEqual(passed_review_groups(groups,{'a':check('a'),'b':check('b')},decisions,known_errors={'a'}),set())

        self.assertEqual(passed_review_groups(groups,{'a':check('a'),'b':check('b')},decisions,known_errors={'a'},allow_assistant_errors=True),{'a','b'})

        self.assertEqual(passed_review_groups(groups,{'a':check('a')},decisions,known_errors={'a'},allow_assistant_errors=True),set())

    def test_pair_cannot_mix_images_or_splits(self):
        body=dict(pair_id='p',source_group='s',image='a.jpg',image_sha256='a',split='train',part='upper',frame='body')
        screen=dict(body,frame='screen')
        validate_pair([body,screen])
        for key,value in [('image','b.jpg'),('image_sha256','b'),('split','dev'),('source_group','other')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_pair([body,dict(screen,**{key:value})])

    def test_training_strata_include_new_sources_not_screen_or_dev(self):
        rows=[dict(question_id='old_body',split='train',frame='body',part='upper'),
              dict(question_id='new_body',split='train',frame='body',part='upper'),
              dict(question_id='new_screen',split='train',frame='screen',part='upper'),
              dict(question_id='dev_body',split='dev',frame='body',part='lower')]
        labels={r['question_id']:dict(semantic_answer='right' if r['frame']=='body' else 'left') for r in rows}
        self.assertEqual(training_strata(rows,labels),{'upper/right':2})
