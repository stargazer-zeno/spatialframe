"""Open the approved machine labels only after verifying all six blind prediction files.

Usage: RUN DEST. Export per-question outcomes, source-cluster paired intervals,
family breakdowns, body/screen pair accuracy and router call rates.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from mirrorframe.io import sha256
from paper_p5_final_run import PUBLIC, ROOT
from paper_p5_sources import load, store

SEEDS = ('20261125','20261126','20261127')


def bootstrap(groups):
    names,index = np.unique(groups,return_inverse=True)
    counts = np.random.default_rng(20260920).multinomial(len(names),np.full(len(names),1/len(names)),2000)
    denom = counts @ np.bincount(index)
    def interval(diff):
        totals = np.bincount(index,weights=diff.mean(axis=0))
        return (100*np.quantile((counts@totals)/denom,[.025,.975])).tolist()
    return interval


def score(run, dest):
    seal = load(run/'blind/seal.json')
    expected = {f'blind/{size}/{seed}.json' for size in ('4B','9B') for seed in SEEDS}
    if set(seal['files'])!=expected or sha256(run/'protocol.json')!=seal['release']:
        raise ValueError('incomplete blind seal')
    predictions = {}
    for name,h in seal['files'].items():
        path = run/name
        if sha256(path)!=h:
            raise ValueError('changed predictions')
        predictions[(path.parent.name,path.stem)] = {r['id']:r for r in load(path)}
    labels = ROOT/'reports/paper_p5_gemini_only/pairs.json'
    audit = load(PUBLIC/'audit.json')
    proposal = PUBLIC/'metadata_group_proposal.json'
    if sha256(labels)!=audit['source_pairs'] or sha256(proposal)!=load(run/'protocol.json')['groups']:
        raise ValueError('scoring inputs changed')
    pairs = load(labels)
    groups = {r['key']:r['proposed_cluster'] for r in load(proposal)}
    if len(set(groups.values()))!=233 or len(pairs)!=312:
        raise ValueError('group denominator')
    ids = {r[frame]['id'] for r in pairs for frame in ('body','screen')}
    if len(ids)!=624 or any(set(bank)!=ids for bank in predictions.values()):
        raise ValueError('prediction coverage')
    dest.mkdir(parents=True,exist_ok=True)
    metrics = {}
    cluster_ci = bootstrap([groups[r['pair_id']] for r in pairs])
    with gzip.open(dest/'questions.jsonl.gz','xt',encoding='utf-8') as stream:
        for size in ('4B','9B'):
            result = metrics[size] = {}
            hits = {}
            for frame in ('body','screen'):
                keys = [r[frame]['id'] for r in pairs]
                gold = np.array(['ABCD'.index(r[frame]['choice']) for r in pairs])
                arms = {}
                for name in predictions[size,SEEDS[0]][keys[0]]['predictions']:
                    hits[frame,name] = {}
                    vanilla,circular,calls = [],[],[]
                    for seed in SEEDS:
                        bank = predictions[size,seed]
                        v,c,a = [],[],[]
                        for key,y in zip(keys,gold,strict=True):
                            row = bank[key]
                            choices = row['predictions'][name]
                            v.append(choices[0]==y)
                            c.append(all(i==y for i in choices))
                            default_call = row['visual_call'] if name in ('RO','R-Marked') else row['init_call'] if name=='Init' else name=='Always-Call'
                            a.append(row['actions'].get(name,default_call))
                        vanilla.append(v);circular.append(c);calls.append(a)
                    entry = arms[name] = dict(tool_call_rate=float(np.mean(calls)))
                    for metric,values in [('vanilla',vanilla),('circular',circular)]:
                        arr = np.asarray(values,dtype=int)
                        hits[frame,name][metric] = arr
                        entry[metric] = dict(correct_by_seed=arr.sum(axis=1).tolist(),accuracy=float(arr.mean()),
                            by_family={f:float(arr[:,[r['family']==f for r in pairs]].mean())
                                       for f in sorted({r['family'] for r in pairs})})
                result[frame] = dict(arms=arms,contrasts={})
                for name in arms:
                    for ref in (('R-Marked','SFT-Cyclic','Gemini Direct') if name=='Init' else ('Init',)):
                        contrast = {}
                        for metric in ('vanilla','circular'):
                            diff = hits[frame,name][metric]-hits[frame,ref][metric]
                            contrast[metric] = dict(delta_pp=100*float(diff.mean()),ci95_pp=cluster_ci(diff),
                                    fixed_by_seed=(diff>0).sum(axis=1).tolist(),harmed_by_seed=(diff<0).sum(axis=1).tolist())
                        result[frame]['contrasts'][name+' minus '+ref] = contrast
                for r,y,key in zip(pairs,gold,keys,strict=True):
                    stream.write(json.dumps(dict(size=size,frame=frame,id=key,pair=r['pair_id'],family=r['family'],
                        group=groups[r['pair_id']],gold=int(y),seeds={s:predictions[size,s][key] for s in SEEDS}))+'\n')
            result['pair_accuracy'] = {name:{metric:float(np.mean(hits['body',name][metric]*hits['screen',name][metric]))
                    for metric in ('vanilla','circular')} for name in result['body']['arms']}
    store(dest/'metrics.json',dict(results=metrics,body=312,screen=312,groups=233,seeds=SEEDS,
            bootstrap=dict(seed=20260920,draws=2000),blind_seal=sha256(run/'blind/seal.json'),
            questions=sha256(dest/'questions.jsonl.gz'),label_origin='Gemini 3.8 Flash'))


if __name__=='__main__':
    score(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
