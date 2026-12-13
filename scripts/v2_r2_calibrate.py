"""Fit R2 binary acceptance and gap cutoffs using only the frozen training folds.

Usage: v2_r2_calibrate.py RUN. Optimize full-denominator circular hits against three frozen SFT-Cyclic seeds. Emit fold
cutoffs for training rows and a refit for subsequent dev/test deployment.
"""
import json
from pathlib import Path
import sys
from mirrorframe.local_selector_v2 import choose
from mirrorframe.frame_geometry_v2 import parse_reference_frame, BODY
from v2_r2_collect import ROOT, FROZEN, read, checked, save


def option(item, candidate):
    if not candidate or parse_reference_frame(item['question'],item['options'])!=BODY:
        return None
    name = candidate.get('anatomy','')
    if not name:
        return None
    target = name.replace('_',' ') if len(item['options'])==4 else name.split('_')[0]
    for i, text in enumerate(item['options']):
        if text.split('.',1)[-1].strip().lower()==target:
            return i
    return None


ACCEPT = (-2,-1,-.5,0,.5,1,1.5,2,3,4,6)
GAP = (0,.25,.5,1,1.5,2,3)
SEEDS = ('20261125','20261126','20261127')


def objective(rows,accept,gap):
    net = taken = 0
    for scores,vote,answer,base_hits in rows:
        if vote is not None and choose(scores,accept,gap) is not None:
            net += len(SEEDS)*int(vote==answer)-base_hits
            taken += 1
    return dict(accept=accept,gap=gap,net_seed_hits=net,adopted=taken,
                fallback_hits=sum(r[3] for r in rows),questions=len(rows))


def fit(rows):
    trials = (objective(rows,a,g) for a in ACCEPT for g in GAP)
    return max(trials,key=lambda x:(x['net_seed_hits'],-x['adopted'],x['accept'],x['gap']))


def training_gold(items):
    goldfile = ROOT/'data/annotations/native_final_review_v2/train_gold.jsonl'
    checked(goldfile,read(goldfile.parent/'manifest.json')['outputs'][goldfile.name])
    labels = list(map(json.loads,goldfile.read_bytes().splitlines()))
    expected = {it['id']:len(it['options']) for it in items}
    if len(labels)!=len(expected) or {r['id']:r['n'] for r in labels}!=expected:
        raise ValueError('Training supervision axis mismatch')
    return {r['id']:'ABCD'[:r['n']].index(r['answer']) for r in labels}


def calibrate(run,banks=None):
    from v2_r2_forward import cyclic, originals
    split = 'train'
    foldfile = ROOT/'reports/v2_r0_readiness/train_5fold.json'
    folds = {r['id']:r['fold'] for r in read(foldfile)}
    checked(foldfile,read(foldfile.parent/'seal.json')[foldfile.name])
    bank = run/split/'observations.jsonl'
    checked(bank,read(bank.parent/'observations_manifest.json')['sha256'])
    items = read(FROZEN/'train.json')
    gold = training_gold(items)
    records = list(map(json.loads,bank.read_bytes().splitlines()))
    if len(items)!=2247 or set(folds)!=set(gold) or set(gold)!={it['id'] for it in items}:
        raise ValueError('Incomplete training axes')
    sizes = {}
    for size in ('4B','9B'):
        raw = banks[size] if banks else {s:originals(size,s,split,items) for s in SEEDS}
        groups = [[] for _ in range(5)]
        for it, rec in zip(items,records,strict=True):
            key = it['id']
            if key!=rec['id'] or it['image_sha256']!=rec['image_sha256']:
                raise ValueError('Unbound training observation')
            scores = rec['scores']
            candidate = rec['candidates'][scores.index(max(scores))] if scores else None
            answer = gold[key]
            hits = sum(all(p==answer for p in cyclic(it['options'],raw[s][key])) for s in SEEDS)
            groups[folds[key]].append((scores,option(it,candidate),answer,hits))
        cuts = [fit(sum(groups[:i]+groups[i+1:],[])) for i in range(5)]
        oof = [objective(group,cut['accept'],cut['gap']) for group,cut in zip(groups,cuts)]
        sizes[size] = dict(folds=cuts,oof=oof,final=fit(sum(groups,[])))
    save(run/'calibration.json',dict(sizes=sizes,training_rows=len(items)))


if __name__=='__main__':
    calibrate(Path(sys.argv[1]))
