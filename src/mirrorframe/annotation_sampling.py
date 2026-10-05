"""Deterministic future-batch human spot checks, called by annotation workflows.

make_plan takes frozen ordered sample IDs; each consecutive group of twenty
gets one seeded random check, including the tail. disposition records actual
human checks separately from group approval; significant errors expand the group.
This does not alter the fully reviewed expansion_v1 acceptance protocol.
"""
import random

PROTOCOL='assisted_group_spotcheck_v1'


def make_plan(sample_ids, seed=20261005):
    ids=list(sample_ids)
    if len(set(ids))!=len(ids):raise ValueError('duplicate sample ID')
    rng=random.Random(seed)
    return dict(protocol=PROTOCOL,seed=seed,group_size=20,groups=[dict(group=i//20+1,members=ids[i:i+20],sampled_id=rng.choice(ids[i:i+20])) for i in range(0,len(ids),20)])


def disposition(plan, checks):
    """checks maps IDs to {reviewer_id, significant_error, resolved} actual reviews.

Caller must validate full annotation confirmation snapshots before supplying
checks. Missing checks keep the group pending; unresolved errors cannot pass.
"""
    members={s for g in plan['groups'] for s in g['members']}
    if set(checks)-members:raise ValueError('unknown checked ID')
    for c in checks.values():
        if not isinstance(c.get('reviewer_id'),str) or not c['reviewer_id'].strip() or type(c.get('significant_error')) is not bool or type(c.get('resolved')) is not bool:raise ValueError('invalid actual check')
    out=[]
    for g in plan['groups']:
        expanded=any(checks.get(s,{}).get('significant_error',False) for s in g['members'])
        required=g['members'] if expanded else [g['sampled_id']]
        passed=all(s in checks and checks[s]['resolved'] for s in required)
        for sid in g['members']:
            out.append(dict(sample_id=sid,protocol=PROTOCOL,group=g['group'],expanded=expanded,group_passed=passed,
                human_checked=sid in checks,human_review=checks.get(sid),label_origin='machine_assisted_human_checked' if sid in checks else 'machine_assisted_group_spotcheck',evidence_verified=False))
    return out
