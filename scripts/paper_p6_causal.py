"""Replay P6b perturbations, seal predictions, then grade them on all dev questions.

Usage: RUN predict|grade. Blind replay checks every clean AG-Agent decision
against the sealed 4B ablation. Condition comparisons use paired source CIs.
"""
from pathlib import Path
import argparse
import numpy as np
from mirrorframe.io import sha256
from native_semantic_evidence import semantic_axes,text_body
from paper_p1_ablate import aligned,gate
from paper_p1_direct import INPUT
from paper_p1_metrics import GOLD
from paper_p5_final_run import RUNS
from paper_p5_final_score import bootstrap
from paper_p5_sources import load,rows,store

P1=RUNS/'p1_direct_20261207T142232Z_pengxingchen-91'
CONDITIONS=('clean','remove','flip','wrong')


def flip_option(index,options):
    if index is None:return None
    _,side,limb=semantic_axes(options)
    choices=np.flatnonzero((side==-side[index]) & (limb==limb[index]))
    if len(choices)!=1:raise ValueError('ambiguous opposing anatomy')
    return int(choices[0])


def readouts(item,record,changed,wrong,policy):
    n=len(item['options'])
    raw=[r['direct'] for r in record['values']]
    clean=[r['marked'] for r in record['values']] if item['observation'] else raw
    result={c:{'overlay':[],'agent':[]} for c in CONDITIONS}
    for shift in range(n):
        order=[(shift+i)%n for i in range(n)]
        opts=[item['options'][i] for i in order]
        names=[text_body(o) for o in opts]
        d=aligned(raw,shift)
        direct=gate.public_raw_choice(d,names)
        for c in CONDITIONS:
            applied=c=='wrong' and changed['changed']
            marked=aligned(wrong if applied else clean,shift) if item['observation'] and c!='remove' else None
            vis=gate.predict_one(policy,d,lambda:marked,raw_choice=direct)
            overlay=order[gate.public_raw_choice(marked,names)] if marked is not None else order[direct]
            side=changed['side'] if applied else record['side']
            match=changed['match'] if applied else record['match']
            if c=='flip':
                side={'left':'right','right':'left',None:None}[side]
                match=flip_option(match,item['options'])
            answer=order[vis.pred]
            if c!='remove' and record['route']:
                if side:
                    _,sides,_=semantic_axes(item['options'])
                    ix=np.flatnonzero(sides==(1 if side=='left' else -1))
                    if len(ix)!=1:raise ValueError('ambiguous side')
                    answer=int(ix[0])
                if match is not None:answer=match
            result[c]['overlay'].append(overlay)
            result[c]['agent'].append(answer)
    return result


def predict(run):
    path=run/'intervene/inputs.json'
    assert sha256(path)==load(run/'intervene/input_seal.json')['rows']
    changes=load(path)
    items=load(INPUT/'dev.json')
    assets=load(run/'source_freeze.json')['assets']
    manifest={}
    for seed in map(str,load(run/'protocol.json')['seeds']):
        policy_file,=[Path(p) for p in assets if p.endswith(f'/{seed}/policy.json')]
        assert sha256(policy_file)==assets[str(policy_file)]
        policy=gate.Policy.from_dict(load(policy_file))
        bank=P1/'ablation_inputs'/seed/'dev.json'
        assert sha256(bank)==load(P1/'ablation_inputs/seal.json')[str(bank.relative_to(P1))]
        ref=P1/'ablations'/seed/'dev.json'
        assert sha256(ref)==load(ref.parent/'seal.json')['dev']
        physical=run/'intervene'/seed/'scores.jsonl'
        assert sha256(physical)==load(physical.parent/'seal.json')['rows']
        records=[]
        for item,b,prior,change,score in zip(items,load(bank),load(ref),changes,rows(physical),strict=True):
            assert all(r['id']==item['id'] for r in (b,prior,change,score))
            pred=readouts(item,b,change,score['values'],policy)
            assert pred['clean']['agent']==prior['predictions']['Init']
            assert pred['remove']['agent']==prior['predictions']['SFT-Cyclic']
            records.append(dict(id=item['id'],group=item['source_group'],predictions=pred,
                exposed=dict(remove=bool(item['observation']),flip=bool(b['side'] or b['match'] is not None),
                             wrong=change['changed'])))
        dest=run/'intervene/blind'/(seed+'.json')
        store(dest,records)
        manifest[seed]=sha256(dest)
    store(run/'intervene/blind/seal.json',manifest)


def grade(run):
    folder=run/'intervene/blind'
    seal=load(folder/'seal.json')
    assert set(seal)==set(map(str,load(run/'protocol.json')['seeds']))
    records=[]
    for seed,h in sorted(seal.items()):
        p=folder/(seed+'.json');assert sha256(p)==h
        records.append(load(p))
    gold={r['id']:ord(r['answer'])-65 for r in rows(GOLD/'val_gold.jsonl')}
    assert all(len(r)==len(gold)==556 and [v['id'] for v in r]==[v['id'] for v in records[0]] for r in records)
    ci=bootstrap([r['group'] for r in records[0]])
    metrics={}
    for arm in ('overlay','agent'):
        metrics[arm]={}
        for name in ('vanilla','circular'):
            comparisons={}
            for c in CONDITIONS:
                hits=np.asarray([[(v['predictions'][c][arm][0]==gold[v['id']] if name=='vanilla'
                           else all(a==gold[v['id']] for a in v['predictions'][c][arm])) for v in batch]
                           for batch in records],dtype=int)
                if c=='clean':baseline=hits
                d=hits-baseline
                mask=np.asarray([[r['exposed'].get(c,True) for r in batch] for batch in records])
                comparisons[c]=dict(correct=hits.sum(axis=1).tolist(),acc=float(hits.mean()),
                    exposed=mask.sum(axis=1).tolist(),exposed_correct=(mask*hits).sum(axis=1).tolist(),
                    exposed_clean_correct=(mask*baseline).sum(axis=1).tolist(),delta_pp=100*float(d.mean()),ci95_pp=ci(d),
                    fixed=(d>0).sum(axis=1).tolist(),harmed=(d<0).sum(axis=1).tolist())
            metrics[arm][name]=comparisons
    store(run/'intervene/metrics.json',dict(results=metrics,blind=sha256(folder/'seal.json'),n=556))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path);cli.add_argument('mode',choices=('predict','grade'))
    args=cli.parse_args()
    (predict if args.mode=='predict' else grade)(args.run.resolve())
