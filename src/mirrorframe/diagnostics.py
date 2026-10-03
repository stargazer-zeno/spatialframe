"""Summaries computed only from recorded predictions, never invented evidence."""
from collections import Counter

from .geometry import iou
from .semantics import canonical, gold_relation


def percentile(values, quantile):
    if not values: return None
    values=sorted(values)
    x=(len(values)-1)*quantile
    lo=int(x);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


def summarize(gold, predictions):
    pred={r['sample_id']:r for r in predictions}
    timing=[r['elapsed_seconds'] for r in predictions if 'elapsed_seconds' in r]
    tokens=[r['generated_tokens'] for r in predictions if 'generated_tokens' in r]
    calls=[r['tool_calls'] for r in predictions if 'tool_calls' in r]
    result={'latency_seconds':{'n':len(timing),'p50':percentile(timing,.5),'p95':percentile(timing,.95)},
        'mean_generated_tokens':sum(tokens)/len(tokens) if tokens else None,
        'mean_tool_calls':sum(calls)/len(calls) if calls else None,
        'failure_reasons':dict(Counter(r['reason'] for r in predictions if r.get('reason')))}
    eligible=[r for r in gold if r.get('evidence_verified')]
    if eligible:
        counts=Counter()
        for r in eligible:
            p=pred.get(r['sample_id'],{});s=p.get('state',{})
            identity=s.get('body_identity')==r.get('body_identity')
            target=isinstance(s.get('target_box'),list) and len(s['target_box'])==4
            owner=isinstance(s.get('owner_box'),list) and len(s['owner_box'])==4
            try: target=target and iou(s['target_box'],r['target_box'])>=.5
            except (ValueError,TypeError): target=False
            try: owner=owner and iou(s['owner_box'],r['owner_box'])>=.5
            except (ValueError,TypeError): owner=False
            try: answer=canonical(p.get('semantic_answer'))==gold_relation(r)
            except ValueError: answer=False
            counts['identity']+=int(identity)
            counts['target_iou_50']+=int(target)
            counts['owner_box_iou_50_proxy']+=int(owner)
            counts['answer_target_owner_identity_joint']+=int(answer and target and owner and identity)
        result['evidence']={'n':len(eligible),**{k:v/len(eligible) for k,v in counts.items()},
            'note':'owner box IoU is a localization proxy, not a complete owner identity audit'}
    else:
        result['evidence']={'n':0,'note':'no independently verified evidence labels; unavailable'}
    return result
