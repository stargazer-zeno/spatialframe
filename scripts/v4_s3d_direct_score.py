"""Audit a sealed SpatialReasoner run. Usage: S3A_RUN PLAN_DIR RUN NEW_OUT.

Reproduce job order from the frozen direct-answer protocol. Accept one
terminal answer tag with an option letter or unique text. Malformed answers
are wrong. Score native and all-rotations-correct separately by source.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys

from v4_s3_assets import sha
from v4_s3_population import EXPECTED, checked, write
from v4_s3_replay import inputs
from v4_s3d_direct import BATCH, PLAN, load_jobs, BACKEND
from v4_s3d_specialist import PARAMS, PIN, PINFILE, options


def normalize(text):
    return ' '.join(text.casefold().split())


def decode(reply, labels):
    """Return a zero-based position in the displayed ordering or -1."""
    if reply.count('<answer>') != 1 or reply.count('</answer>') != 1:
        return -1
    match = re.search(r'<answer>([^<>]+)</answer>\s*$',reply)
    if not match:
        return -1
    answer = normalize(match.group(1))
    if re.fullmatch('[a-d]',answer):
        k = ord(answer)-ord('a')
        return k if k<len(labels) else -1
    candidates = [i for i,s in enumerate(labels) if normalize(s)==answer]
    return candidates[0] if len(candidates)==1 else -1


def provenance(folder):
    seal = json.loads((folder/'seal.json').read_bytes())
    p = json.loads(checked(folder/'protocol.json',seal['protocol']))
    model = p['model']
    pins = json.loads(checked(PINFILE,PIN))
    source = {n:sha(Path(__file__).with_name(n)) for n in ('v4_s3d_direct.py','v4_s3d_specialist.py')}
    if (p['backend']!=BACKEND or p['source']!=source or p['plan']!=PLAN or p['device']!='cuda:0' or not p['gpuq']
            or p['dataset'] not in EXPECTED or type(p['native']) is not bool
            or p['batch']!=BATCH or p['max_new_tokens']!=PARAMS['max_new_tokens']
            or p['attention']!='sdpa' or p['evidence_verified'] is not False
            or model['pin']!=PIN or model['repo']!=pins['model'] or model['revision']!=pins['revision']
            or set(model['hashes'])!=set(pins['files'])
            or any(len(v['digest'])==64 and model['hashes'][k]!=v['digest'] for k,v in pins['files'].items())):
        raise ValueError('unrecognized benchmark run')
    return p,seal


def extract(rows, jobs, questions):
    answers = defaultdict(list)
    for j,(row,(job,_,_)) in enumerate(zip(rows,jobs,strict=True)):
        uid,perm = job['uid'],job['perm']
        if (row['job']!=job or row['batch_start']!=j-j%BATCH
                or not math.isfinite(row['batch_seconds']) or row['batch_seconds']<=0
                or type(row['tokens']) is not int or not 0<=row['tokens']<=PARAMS['max_new_tokens']
                or job['turn']!=len(answers[uid]) or (not answers[uid] and perm!=list(range(len(perm))))):
            raise ValueError('response order, timing or protocol mismatch')
        k = decode(row['reply'],options(questions[uid],perm))
        answers[uid].append(perm[k] if k>=0 else -1)
    return answers


def stats(ids, answers, gold, native_only):
    values = [answers[i] for i in ids]
    row = dict(n=len(ids),calls=sum(map(len,values)),invalid=sum(a.count(-1) for a in values),
               correct=sum(answers[i][0]==gold[i] for i in ids),
               native_invalid=sum(a[0]<0 for a in values))
    if not native_only:
        row.update(circular_correct=sum(all(v==gold[i] for v in answers[i]) for i in ids),
                   consistent=sum(min(a)>=0 and len(set(a))==1 for a in values))
    return row


def score(scope, plan, folder, out):
    p,seal = provenance(folder)
    ds,native = p['dataset'],p['native']
    jobs = list(load_jobs(scope,plan,ds,native))
    if p['n']!=len(jobs):
        raise ValueError('question count drift')
    index,q = (inputs(scope,k) for k in ('index.json','questions.json'))
    replies = checked(folder/'replies.jsonl',seal['replies']).splitlines()
    pred = extract(map(json.loads,replies),jobs,q)
    if set(pred)!={k for k,m in index.items() if m['dataset']==ds}:
        raise ValueError('incomplete predictions')
    by = defaultdict(list)
    for i,answers in pred.items():
        if len(answers)!=(1 if native else len(q[i]['options'])):
            raise ValueError('incomplete rotations')
        meta = index[i]
        for label in ('full','clean'):
            if label=='clean' and meta['train_overlap']:
                continue
            by[label].append(i)
            by[label+'/'+meta['subset']].append(i)
            if meta['sympl']:
                by[label+'/sympl_core'].append(i)
    gold = inputs(scope,'gold.json')
    report = {k:stats(ids,pred,gold,native) for k,ids in by.items()}
    out.mkdir(parents=True)
    digest = write(out/'summary.json',report)
    print(write(out/'audit.json',dict(run=sha(folder/'seal.json'),summary=digest,protocol=p,
            evidence_verified=False,scorer=sha(Path(__file__)),semantic_indices=write(out/'decisions.json',pred))))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
