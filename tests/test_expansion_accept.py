"""Test quota preservation and future grouped review provenance without models.

Usage: unittest discovery; synthetic pairs/checks exercise rank-based selection,
tail sampling, error escalation and exclusion of invented human confirmation.
"""
import unittest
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


if __name__=='__main__':unittest.main()
