"""Verify the online P6c router against frozen P3a actions before any timed run.

Usage: RUN. Compare single-question routing against sealed dev batch decisions
on the prespecified 100 items. Timing workers never read this diagnostic.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from mirrorframe.io import sha256
from paper_p5_final_run import ROOT,RUNS
from paper_p5_sources import load,store
from paper_p6_causal import P1,INPUT,gate
from paper_p6_live import balanced_action,encoder,matrix


def verify(run):
    hist=RUNS/'p3a_route_20261208T065208Z_pengxingchen-91'
    seal=load(hist/'blind_seal.json')
    for name in ('dev_blind.jsonl.gz','columns.json','protocol.json'):
        assert sha256(hist/name)==seal[name]
    with gzip.open(hist/'dev_blind.jsonl.gz') as f:
        reference={(row['seed'],row['id']):row for line in f for row in [json.loads(line)]}
    plan=load(run/'protocol.json')
    point=plan['p6c']['router']
    column=load(hist/'columns.json').index(point)
    inputs={it['id']:it for it in load(INPUT/'dev.json')}
    assert sha256(run/'profile_ids.json')==plan['sample']
    ids=load(run/'profile_ids.json')
    with gzip.open(ROOT/'reports/paper_p3a_routing/policy_bank.json.gz') as f:
        models=json.load(f)
    cfg=load(hist/'protocol.json')
    result={}
    for seed in plan['seeds']:
        s=str(seed);bank=models[s];conf=cfg['configs'][s]
        vocab=encoder([{'question':x[0]} for x in bank['features']])
        trained=matrix(bank['features'],vocab)
        gains=np.array(bank['gains'])
        source=P1/'ablation_inputs'/s/'dev.json'
        assert sha256(source)==load(P1/'ablation_inputs/seal.json')[str(source.relative_to(P1))]
        data={r['id']:r for r in load(source)}
        flags={}
        for key in ids:
            raw=gate.rotations([v['direct'] for v in data[key]['values']])
            choice,u=balanced_action(inputs[key],raw.features,vocab,trained,gains,conf,point)
            orig=reference[seed,key]
            ref=np.unpackbits(np.frombuffer(bytes.fromhex(orig['bits']),dtype=np.uint8))[column]
            if choice!=bool(ref) or not np.allclose(u,orig['local_advantage'],rtol=1e-9,atol=1e-9):
                raise ValueError('single-query routing differs from frozen batch')
            flags[key]=choice
        result[s]=dict(verified=len(flags),calls=sum(flags.values()),actions=flags)
    store(run/'live_router_preflight.json',dict(results=result,reference=seal['dev_blind.jsonl.gz'],
        sample=sha256(run/'profile_ids.json'),point=point,worker=sha256(Path(__file__)),live=sha256(Path(__file__).with_name('paper_p6_live.py')),
        scope='offline single-query parity; no timing or tool observations counted'))


if __name__=='__main__':verify(Path(sys.argv[1]))
