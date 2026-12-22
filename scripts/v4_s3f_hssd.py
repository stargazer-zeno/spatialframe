"""Recheck HSSD strict answers and test one post-hoc format sensitivity.

Usage: S3A_RUN S3D_RUN HSSD_RUN STRICT_SCORE_DIR NEW_REPORT. Only sealed
3,532-call runs are accepted. Outputs paired comparisons and anonymous
semantic predictions, without replacing the predeclared strict scorer.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs
from v4_s3d_direct import load_jobs
from v4_s3d_direct_score import decode, extract, normalize, provenance, stats
from v4_s3d_specialist import options
from v4_s3d_scene_score import read_decisions, pair_ids
from v4_s3f_compare import difference


def displayed(text, labels):
    """Only add exact complete displayed options with matching letter and text."""
    strict = decode(text, labels)
    if strict >= 0:
        return strict, 'strict'
    if text.count('<answer>') != 1 or text.count('</answer>') != 1:
        return -1, 'tag_count'
    found = re.search(r'<answer>([^<>]+)</answer>\s*$', text)
    if not found:
        return -1, 'not_terminal'
    answer = normalize(found[1])
    for k, label in enumerate(labels):
        if answer == normalize(f'{chr(65+k)}. {label}'):
            return k, 'displayed'
    return -1, 'other'


def sensitivity(rows, questions, strict):
    candidates = {i: list(seq) for i, seq in strict.items()}
    counts = dict(all=Counter(), native=Counter())
    for row in rows:
        job = row['job']
        i, turn, perm = job['uid'], job['turn'], job['perm']
        k, reason = displayed(row['reply'], options(questions[i], perm))
        mapped = perm[k] if k >= 0 else -1
        old = strict[i][turn]
        if (old >= 0 and mapped != old) or (old < 0 and reason == 'strict'):
            raise ValueError('strict prediction drift')
        candidates[i][turn] = mapped
        counts['all'][reason] += 1
        if not turn:
            counts['native'][reason] += 1
    return candidates, counts


def contrast(ids, index, answers, scene, gold, pairs):
    native = {i: dict(joint=scene[i]['joint'], direct=answers[i][0]) for i in ids}
    circular = {i: dict(joint=scene[i]['joint'], direct=seq[0] if min(seq)>=0 and len(set(seq))==1 else -1)
                for i in ids for seq in (answers[i],)}
    rows = [p for p in pairs if p[0] in answers and p[1] in answers]
    if len(rows) != 832:
        raise ValueError('incorrect mirror population')
    mirror = {a: {m: int(native[a][m]==gold[a] and native[b][m]==gold[b])
                  for m in ('joint', 'direct')} for a,b in rows}
    ones = {i: 1 for i in mirror}
    return dict(scores=stats(ids, answers, gold, False),
                native=difference(ids, index, native, gold, 'joint', 'direct'),
                circular=difference(ids, index, circular, gold, 'joint', 'direct')['delta'],
                mirror_both={m: sum(r[m] for r in mirror.values()) for m in ('joint','direct')},
                mirror_delta=difference(list(mirror), index, mirror, ones, 'joint', 'direct')['delta'])


def evaluate(scope, run, model, scores, dest):
    protocol, seal = provenance(model)
    if protocol['dataset'] != 'HSSD' or protocol['native'] or protocol['n'] != 3532:
        raise ValueError('complete HSSD run required')
    receipt = json.loads((scores/'audit.json').read_bytes())
    if (receipt['run'] != sha(model/'seal.json') or receipt['protocol'] != protocol or
            receipt['scorer'] != sha(Path('scripts/v4_s3d_direct_score.py'))):
        raise ValueError('different run or scoring source')
    index, q = (inputs(scope, k) for k in ('index.json', 'questions.json'))
    jobs = load_jobs(scope, run/'direct', 'HSSD', False)
    rows = list(map(json.loads, checked(model/'replies.jsonl', seal['replies']).splitlines()))
    strict = extract(rows, jobs, q)
    if strict != json.loads(checked(scores/'decisions.json', receipt['semantic_indices'])):
        raise ValueError('different predictions')
    ids = sorted(strict)
    if len(ids)!=1666 or any(len(strict[i])!=len(q[i]['options']) for i in ids):
        raise ValueError('rotation coverage')
    extra, counts = sensitivity(rows, q, strict)
    scene, _, sensor = read_decisions(scope, run, q)
    gold = inputs(scope, 'gold.json')
    pairs = pair_ids(index, scene, gold)
    base = json.loads(checked(scores/'summary.json', receipt['summary']))
    records = {k: contrast(ids, index, replies, scene, gold, pairs)
               for k, replies in [('strict', strict), ('displayed_posthoc', extra)]}
    if records['strict']['scores'] != base['full'] or base['full'] != base['clean']:
        raise ValueError('score mismatch')
    invalid_by_task = Counter(index[i]['subset'] for i in ids if strict[i][0]<0)
    dest.mkdir(parents=True)
    digest = write(dest/'extended.json', extra)
    print(write(dest/'analysis.json', dict(source=sha(scores/'audit.json'), seal=seal,
        s3d=sensor['replay']['sha256'], script=sha(Path(__file__)), extended=digest,
        groups=len({index[i]['group'] for i in ids}), format_counts=counts, results=records,
        invalid_native=invalid_by_task, at_token_cap=sum(r['tokens']==512 for r in rows),
        joint_correct=sum(scene[i]['joint']==gold[i] for i in ids), evidence_verified=False)))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
