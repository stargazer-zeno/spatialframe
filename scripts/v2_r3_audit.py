"""Independently check R3 training receipts and targets. Usage: v2_r3_audit.py RUN.

Verify supervision against the original train labels, exposure multiplicity,
real optimizer logs and adapter file digests before blind forward collection.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from v2_r3_build_data import ROOT, SEEDS, checked, read, write


def audit(run):
    file = ROOT/'data/annotations/native_final_review_v2/train_gold.jsonl'
    labels = {r['id']:r for r in map(json.loads,checked(file,read(file.parent/'manifest.json')['outputs'][file.name]).read_bytes().splitlines())}
    seals = read(run/'corpus_seal.json')
    reports = {}
    for name in ('smoke',*map(str,SEEDS)):
        seed = SEEDS[0] if name=='smoke' else int(name)
        p = run/f'train_{seed}.json'
        rows = read(checked(p,seals[p.name]))
        seen = defaultdict(set)
        counts = Counter()
        for row in rows:
            label = labels[row['id']]
            orig = (row['shift']+'ABCD'.index(row['target'])) % label['n']
            if 'ABCD'[orig]!=label['answer']:
                raise ValueError('Rotated target differs from gold')
            seen[row['id']].add(row['shift'])
            counts[row['kind']] += 1
        if (set(seen)!=set(labels) or any(len(v)!=2 for v in seen.values()) or
            counts!=dict(direct=1348,clean=1573,flip=450,wrong_box=449,boundary=674)):
            raise ValueError('Exposure or quota mismatch')
        folder = run/name
        receipt = read(folder/'receipt.json')
        logs = list(map(json.loads,(folder/'steps.jsonl').read_bytes().splitlines()))
        n = 16 if name=='smoke' else 4494
        if (receipt['steps']!=n or [r['step'] for r in logs]!=list(range(1,n+1)) or
            not all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in logs) or
            receipt['l1_change']<=0 or receipt['reload_max_abs']!=0):
            raise ValueError('Invalid optimizer/reload receipt')
        checked(folder/name/'adapter_model.safetensors',receipt['weights'])
        checked(folder/name/'adapter_config.json',receipt['config'])
        reports[name] = dict(receipt,counts=counts)
    write(run/'training_audit.json',reports)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
