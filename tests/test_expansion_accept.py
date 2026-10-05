"""Test quota preservation and future grouped review provenance without models.

Usage: unittest discovery; synthetic pairs/checks exercise rank-based selection,
tail sampling, error escalation and exclusion of invented human confirmation.
"""
import unittest
import json
from mirrorframe.expansion_accept import choose_pairs
from mirrorframe.annotation_sampling import make_plan, disposition


class SamplingTests(unittest.TestCase):
    def test_deterministic_groups_and_tail(self):
        ids=[str(i) for i in range(43)]
        p=make_plan(ids);self.assertEqual(p,make_plan(ids))
        self.assertEqual([len(g['members']) for g in p['groups']],[20,20,3])
        self.assertTrue(all(g['sampled_id'] in g['members'] for g in p['groups']))
        with self.assertRaises(ValueError):make_plan(['x','x'])

    def test_error_expands_only_affected_group_without_faking_human_checks(self):
        p=make_plan([str(i) for i in range(40)])
        c={g['sampled_id']:dict(reviewer_id='001',significant_error=False,resolved=True) for g in p['groups']}
        rows=disposition(p,c);self.assertTrue(all(r['group_passed'] for r in rows))
        self.assertEqual(sum(r['human_checked'] for r in rows),2)
        self.assertTrue(all(r['human_review'] is None for r in rows if not r['human_checked']))
        c[p['groups'][0]['sampled_id']]['significant_error']=True
        rows=disposition(p,c);self.assertFalse(any(r['group_passed'] for r in rows[:20]));self.assertTrue(all(r['group_passed'] for r in rows[20:]))
        for sid in p['groups'][0]['members']:c.setdefault(sid,dict(reviewer_id='001',significant_error=False,resolved=True))
        self.assertTrue(all(r['group_passed'] for r in disposition(p,c)))
        c['0']['resolved']=False;self.assertFalse(disposition(p,c)[0]['group_passed'])


class AcceptTests(unittest.TestCase):
    def test_frozen_rank_and_parent_preserved(self):
        parent=[];new=[];old={};sel={}
        for split,quota in [('train',160),('dev',40)]:
            for part in ['human_upper_limb','human_lower_limb']:
                for i in range(quota+2):
                    pid=f'{split}_{part}_{i}'
                    pair=[dict(sample_id=pid+'_'+f,pair_id=pid,frame=f,source_group=pid,image=pid+'.jpg',split=split) for f in ['body','screen']]
                    s=dict(pilot_split=split,part=part,stratum_rank=i)
                    if i==0:parent+=pair;old[pid]=s
                    else:new+=pair;sel[pid]=s
        main,reserve=choose_pairs(parent,list(reversed(new)),sel,old)
        self.assertEqual(len(main),800);self.assertEqual(len(reserve),16)
        self.assertEqual(main[:len(parent)],parent)
        self.assertTrue(all(int(r['pair_id'].rsplit('_',1)[1])>= (160 if r['split']=='train' else 40) for r in reserve))
        with self.assertRaises(ValueError):choose_pairs(parent,new+new[:1],sel,old)
        with self.assertRaises(ValueError):choose_pairs(parent,new[:10],sel,old)


class EvaluationTests(unittest.TestCase):
    def test_expansion_prompts_are_identical_to_frozen_method_and_ignore_gold(self):
        from mirrorframe.expansion_diagnostic import prompt, GROUPS
        from mirrorframe.fixed_tool_diagnostic import prompt as parent
        clean=dict(question='人物的手属于其自身的左侧还是右侧？')
        poisoned=dict(clean,semantic_answer='right',image='left.jpg',pair_answer='left',keypoints={'gold':[1,2]})
        for g in GROUPS:self.assertEqual(prompt(poisoned,g),parent(clean,g))

    def test_metrics_use_actual_denominators_and_missing_tool_is_not_success(self):
        from mirrorframe.expansion_report import calculate
        base=dict(pair_id='pair',source_group='source',target_box=[0,0,10,10],owner_box=[0,0,40,40],keypoints={'left_shoulder':[10,10],'right_shoulder':[20,10]})
        gold=[dict(base,sample_id=f,frame=f,question='人物的手属于其自身的左侧还是右侧？' if f=='body' else '手中心位于双肩中点哪一侧？',semantic_answer='left') for f in ['body','screen']]
        predictions={g:[dict(sample_id=r['sample_id'],raw=dict(text=json.dumps(dict(semantic_answer='left')),elapsed_seconds=1)) for r in gold] for g in ['A','V0','VD','C0','CR','CT']}
        predictions['CT'][0]['raw']['text']='bad format'
        tools={r['sample_id']:dict(status='unavailable',observations={},elapsed_seconds=1,tool_calls=1,error='no detection') for r in gold}
        m,_=calculate(gold,predictions,tools,[('C0','CT')])
        self.assertEqual(m['groups']['CT']['accuracy'],.5)
        self.assertEqual(m['groups']['CT']['pair_accuracy'],0)
        self.assertEqual(m['comparisons']['C0_CT']['right_to_wrong'],1)
        self.assertEqual(m['calculators']['automatic_available'],0)
        self.assertTrue(m['scope'].startswith('1 assisted'))


if __name__=='__main__':unittest.main()
