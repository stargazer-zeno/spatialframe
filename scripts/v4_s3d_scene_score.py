"""Recount S3d scenes and official circular scores. Usage: S3A_RUN S3D_RUN NEW_OUT.

Replay sealed decisions, match every official rotated label to its source
option, and verify mirror-pair membership. Compute complete and non-overlap
results with paired group intervals. Never train or modify a prediction.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from mirrorframe.scene_queries_v4 import Scene
from mirrorframe.scene_geometry_v4 import MODES, replay
from v4_s3_assets import sha
from v4_s3_population import ASSETS, PINS, REPORT, checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import paired, SEED
from v4_s3c_score import table
from v4_s3d_circular import TABLES, rows, rotation
from v4_s3d_detect import plan
from v4_s3d_replay import sensors
from v4_s3d_verify import verify, records


def normalize(s):
    return ' '.join(s.lower().split())


def read_decisions(scope,run,questions):
    sealed = sensors(run)
    main = verify(run/'replay',['scenes.jsonl','predictions.jsonl'])
    if main['protocol']['sensors'] != {k:v['sha256'] for k,v in sealed.items()}:
        raise ValueError('sensor mismatch')
    tasks,mapping = plan(scope)
    obs = records(run/'replay/scenes.jsonl',tasks,'key')
    answers = records(run/'replay/predictions.jsonl',mapping)
    pred = {}
    for uid,r in mapping.items():
        key = r['observation']
        q = Scene(**r['query'])
        recomputed = replay(q,obs[key])
        entry = answers[uid]
        if entry['key'] != key or json.loads(json.dumps(recomputed)) != entry['answers']:
            raise ValueError('decision replay mismatch')
        labels = list(map(normalize,questions[uid]['options']))
        if len(set(labels))!=len(labels):
            raise ValueError('duplicate options')
        pred[uid] = {k:-1 if v['answer'] is None else labels.index(v['answer'])
                     for k,v in recomputed.items()}
    return pred,answers,dict(**sealed,replay=main)


def circular(run,questions,pred,gold):
    receipt = json.loads((run/'circular/audit.json').read_bytes())
    if (receipt['scope'] != SCOPE_SHA or receipt['code'] != sha(Path('scripts/v4_s3d_circular.py'))
            or receipt['tables'] != json.loads(json.dumps(TABLES))):
        raise ValueError('rotation provenance')
    expected = json.loads(checked(run/'circular/permutations.json',receipt['permutations']))
    counts = Counter()
    hits = defaultdict(Counter)
    for ds in TABLES:
        for uid,row in rows(ds):
            q = questions[uid]
            options = [row[c] for c in 'ABCD' if row[c]]
            perm = rotation(q,options)
            label = 'ABCD'.index(row['answer'])
            if (perm!=expected[uid][counts[uid]] or perm[label]!=gold[uid] or q['question']!=row['question']):
                raise ValueError('wrong permutation or gold')
            counts[uid] += 1
            for mode,idx in pred[uid].items():
                voted = -1 if idx<0 else perm.index(idx)
                hits[uid][mode] += int(voted==label)
    if set(counts)!=set(pred) or set(expected)!=set(pred):
        raise ValueError('missing question')
    for uid,n in counts.items():
        if n!=len(questions[uid]['options']) or n!=len(expected[uid]):
            raise ValueError('missing rotation')
        for mode,idx in pred[uid].items():
            if (hits[uid][mode]==n) != (idx==gold[uid]):
                raise ValueError('non-invariant mapping')
    return dict(trace=receipt,questions=len(counts),rotations=sum(counts.values()),
                all_permutations_reproduced=True)


def pair_ids(index,ids,gold):
    filename = 'sealed_gold/3DSRBench.jsonl'
    digest = json.loads(checked(REPORT/'seal.json',PINS['seal.json']))['manifests'][filename]
    mapping = defaultdict(dict)
    seen = set()
    for row in map(json.loads,checked(ASSETS/filename,digest).splitlines()):
        uid = row['id']
        key = row['source'],row['flip_pair_id']
        flag = row['flipped']
        if (uid in seen or flag in mapping[key] or row['answer_index']!=gold[uid]
                or key[0]!=index[uid]['dataset']):
            raise ValueError('bad pair')
        mapping[key][flag] = uid
        seen.add(uid)
    counts = Counter(map(len,mapping.values()))
    if seen!=set(ids) or counts!={2:3364,1:95}:
        raise ValueError('pair coverage')
    pairs = [(g[False],g[True]) for g in mapping.values() if len(g)==2]
    for a,b in pairs:
        if any(index[a][k]!=index[b][k] for k in ('dataset','group','subset','train_overlap')):
            raise ValueError('paired group mismatch')
    return pairs


def mirror(group,pairs,index,questions,pred,gold):
    keys = set(group)
    selected = [(a,b) for a,b in pairs if a in keys and b in keys]
    same = [(a,b) for a,b in selected if questions[a]['options']==questions[b]['options']]
    result = dict(n=len(selected),singletons=len(group)-2*len(selected),
                  changed_vocabulary_or_order=len(selected)-len(same))
    for name,items in [('all',selected),('change',[(a,b) for a,b in same if gold[a]!=gold[b]]),
                       ('preserve',[(a,b) for a,b in same if gold[a]==gold[b]])]:
        if not items:
            continue
        r = dict(n=len(items),scores={})
        groups = [index[a]['group'] for a,b in items]
        successes = {}
        for m in MODES:
            x,y = [np.array([pred[t[k]][m] for t in items]) for k in (0,1)]
            a,b = [np.array([gold[t[k]] for t in items]) for k in (0,1)]
            valid = (x>=0) & (y>=0)
            ok = (x==a) & (y==b)
            successes[m] = ok.astype(int)
            r['scores'][m] = dict(available=int(valid.sum()),both=int(ok.sum()),
                    original=int((x==a).sum()),flipped=int((y==b).sum()),
                    agreement_with_change=int((valid & ((x!=y)==(a!=b))).sum()) if name!='all' else None)
        r['delta'] = {m:paired(groups,successes['joint'],successes[m],np.ones(len(items),int))
                      for m in ('independent','planar','camera')}
        result[name] = r
    return result


def report(index,questions,pred,answers,gold,pairs):
    by = defaultdict(list)
    for i in sorted(pred):
        r = index[i]
        ds = r['dataset']
        for label in ('full','clean'):
            if label=='clean' and r['train_overlap']:
                continue
            name = ds+'/'+label
            by[name].append(i)
            by[name+'/'+r['subset']].append(i)
            if r['sympl']:
                by[name+'/sympl_core'].append(i)
            if r['subset'] in ('orientation_in_front_of','orientation_on_the_left','multi_object_facing'):
                by[name+'/frame_tasks'].append(i)
    result = {}
    for name,group in by.items():
        row = table(group,index,pred,gold,MODES)
        row['n'] = len(group)
        row['failures'] = Counter(answers[i]['answers']['joint']['reason'] for i in group)
        row['reassigned'] = sum(any(answers[i]['answers']['joint']['ranks'] or []) for i in group)
        if name.count('/')==1 or name.endswith('/frame_tasks'):
            row['pairs'] = mirror(group,pairs,index,questions,pred,gold)
        result[name] = row
    return result


def score(scope,run,out):
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    pred,answers,receipts = read_decisions(scope,run,questions)
    gold = inputs(scope,'gold.json')
    rotations = circular(run,questions,pred,gold)
    pairs = pair_ids(index,pred,gold)
    summary = report(index,questions,pred,answers,gold,pairs)
    out.mkdir(parents=True)
    digest = write(out/'scene.json',summary)
    print(write(out/'audit.json',dict(scope=SCOPE_SHA,runs=receipts,summary=digest,scorer=sha(Path(__file__)),
                rotations=rotations,pairs=len(pairs),evidence_verified=False,
                bootstrap=dict(seed=SEED,draws=10000))))


if __name__ == '__main__':
    score(*map(Path,sys.argv[1:]))
