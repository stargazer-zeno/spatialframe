"""Fit R2 binary acceptance and gap cutoffs using only the frozen training folds.

Usage: v2_r2_calibrate.py RUN. Optimize correct minus incorrect anatomy votes
(relative to abstention) on train questions with anatomical options. Emit fold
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


def fit(rows):
    best, result = None, None
    for accept in (-4,-2,0,1,2,4,8):
        for gap in (0,.25,.5,1,2,4):
            wins = losses = 0
            for scores, vote, answer in rows:
                if vote is not None and choose(scores,accept,gap) is not None:
                    wins += vote==answer
                    losses += vote!=answer
            objective = (wins-losses,-losses,accept,gap)
            if best is None or objective>best:
                best, result = objective,dict(accept=accept,gap=gap,wins=wins,losses=losses)
    return result


def calibrate(run):
    split = 'train'
    foldfile = ROOT/'reports/v2_r0_readiness/train_5fold.json'
    folds = {r['id']:r['fold'] for r in read(foldfile)}
    checked(foldfile,read(foldfile.parent/'seal.json')[foldfile.name])
    bank = run/split/'observations.jsonl'
    checked(bank,read(bank.parent/'observations_manifest.json')['sha256'])
    items = read(FROZEN/'train.json')
    goldfile = ROOT/'data/annotations/native_official_v3/train_gold.jsonl'
    checked(goldfile,read(goldfile.parent/'manifest.json')['outputs'][goldfile.name])
    gold = {r['id']:'ABCD'.index(r['answer']) for r in map(json.loads,goldfile.read_bytes().splitlines())}
    groups = [[] for _ in range(5)]
    for it, rec in zip(items,map(json.loads,bank.read_bytes().splitlines()),strict=True):
        if it['id']!=rec['id'] or it['image_sha256']!=rec['image_sha256']:
            raise ValueError('Unbound training observation')
        scores = rec['scores']
        candidate = rec['candidates'][scores.index(max(scores))] if scores else None
        groups[folds[it['id']]].append((scores,option(it,candidate),gold[it['id']]))
    save(run/'calibration.json',dict(folds=[fit(sum(groups[:i]+groups[i+1:],[])) for i in range(5)],
                                    final=fit(sum(groups,[])),training_rows=sum(map(len,groups))))


if __name__=='__main__':
    calibrate(Path(sys.argv[1]))
