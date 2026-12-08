"""Score sealed P4 scale and routing endpoints with paired source intervals.

Usage: RUN REPORT. Opens the development and historical test labels only after
all model/action seals are validated. Exports per-item predictions, the full
routing sweep, scale differences and measured resource usage.
"""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from paper_p1_direct import digest,save
from paper_p1_evidence import read
from paper_p1_metrics import GOLD
from paper_p1_recount import endpoint_answers
from paper_p3a_policy import SEEDS
from paper_p4_forward import public

CORE=('Zero-shot','SFT-Single','SFT-Cyclic','RO','R-Marked','Init','Always-Call')
PAIRS=(('SFT-Single','SFT-Cyclic'),('SFT-Cyclic','RO'),('RO','R-Marked'),('R-Marked','Init'),
       ('Init','Always-Call'),('Gemini','Init'),('Init-4B-policy','Init'),('Zero-shot','SFT-Single'))
P1=Path('reports/paper_p1_baselines')


def seals(run):
    checked={}
    for split in ('dev','test'):
        directory=run/'blind'/split
        manifest=read(directory/'seal.json')
        assert set(manifest)==set(map(str,SEEDS))
        for seed,h in manifest.items():assert digest(directory/(seed+'.json'))==h
        checked[split]=digest(directory/'seal.json')
    return checked


def cached_baselines(items,split):
    info=read(P1/'manifest.json')
    p1=Path(info['run'])
    endpoints={}
    for method,folder in [('Zero-shot','9B'),('Gemini','api')]:
        seal=p1/folder/'seal.json'
        assert digest(seal)==read(P1/'seal.json')[str(seal.relative_to(p1))]
        hashes=read(seal)['files'];pred=[]
        for it in items:
            path=p1/folder/split/(it['id']+'.json')
            assert digest(path)==hashes[str(path.relative_to(p1))]
            pred.append(endpoint_answers(it,read(path),False))
        endpoints[method]=pred
    return endpoints


def clustered(groups):
    unique,idx=np.unique(groups,return_inverse=True)
    w=np.random.default_rng(20260920).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)[:,idx].astype(float)
    return w/w.sum(axis=1,keepdims=True)


def paired(delta,weights):
    return dict(mean=float(delta.mean()),ci95=np.quantile(weights@delta.mean(axis=0),[.025,.975]).tolist(),
        per_seed_net=delta.sum(axis=1).tolist(),fixed=np.maximum(delta,0).sum(axis=1).tolist(),
        harmed=np.maximum(-delta,0).sum(axis=1).tolist())


def summarize(run,split,archive,old):
    items=public(split);groups=[v['source_group'] for v in items]
    gold={r['id']:r for r in map(json.loads,(GOLD/(('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
    y=np.array(['ABCD'.index(gold[it['id']]['answer']) for it in items])
    family=np.array([gold[it['id']]['family'] for it in items])
    cfg=read(run/'heads/routing.json')
    grid=list(cfg['configs'][str(SEEDS[0])]['points'])
    names=[*CORE,'Gemini','Init-4B-policy','Always-Skip',*grid]
    names.extend(prefix+label for prefix in ('Random:','Random-matched:') for label in cfg['picks'])
    cached=cached_baselines(items,split)
    n=len(items); shape=(3,n,len(names))
    mats={k:np.zeros(shape) for k in ('vanilla','circular','call')}
    four={m:{arm:[] for arm in CORE+('Gemini',)} for m in ('vanilla','circular')}
    for j,seed in enumerate(SEEDS):
        blind=read(run/'blind'/split/f'{seed}.json')
        assert len(blind)==n
        masks=np.unpackbits(np.array([np.frombuffer(bytes.fromhex(r['bits']),np.uint8) for r in blind]),axis=1)[:,:len(grid)]
        exact={}
        for label,point in cfg['picks'].items():
            rate=masks[:,grid.index(point)].mean()
            exact[label]=(np.random.default_rng(20260920+seed).random((128,n))<rate).sum(axis=0)
        for i,(it,r) in enumerate(zip(items,blind,strict=True)):
            assert r['id']==it['id']
            preds=dict(r['predictions'],**{k:v[i] for k,v in cached.items()})
            skip=preds['SFT-Cyclic'];call=preds['Always-Call']
            assert preds['Init']==(call if r['request'] else skip)
            preds['Always-Skip']=skip
            weights=np.concatenate((masks[i],[r['random'][k]/128 for k in cfg['picks']],[exact[k][i]/128 for k in cfg['picks']]))
            num=len(names)-len(weights)
            mats['call'][j,i,:num]=[float(name=='Always-Call' or (name in ('RO','R-Marked','Init') and r['request']) or
                                           (name=='Init-4B-policy' and r['transfer_request'])) for name in names[:num]]
            mats['call'][j,i,num:]=weights
            for metric in ('vanilla','circular'):
                hit=lambda a: (a[0]==y[i] if metric=='vanilla' else all(v==y[i] for v in a))
                mats[metric][j,i,:num]=[hit(preds[name]) for name in names[:num]]
                mats[metric][j,i,num:]=(1-weights)*hit(skip)+weights*hit(call)
            archive.write(json.dumps(dict(r,split=split,seed=seed,group=groups[i],family=family[i],gold=int(y[i]),
                predictions=preds,random_matched={k:int(v[i]) for k,v in exact.items()}),separators=(',',':'))+'\n')
        for arm in four['vanilla']:
            mapped={'Zero-shot':'Base','Gemini':'Gemini-3.8-flash'}.get(arm,arm)
            ref=[old[split,seed,it['id'],mapped] for it in items]
            for metric in four:four[metric][arm].append(np.array([int(v[metric]) for v in ref]))
    weights=clustered(groups);stats={a:{} for a in names};pairs={};scales={}
    for metric,values in mats.items():
        means=values.mean(axis=0)
        ci=np.quantile(weights@means,[.025,.975],axis=0)
        families={k:values[:,family==k,:].mean(axis=1) for k in sorted(set(family))}
        counts=values.sum(axis=1)
        for j,name in enumerate(names):
            stats[name][metric]=dict(mean=float(means[:,j].mean()),counts=counts[:,j].tolist(),ci95=ci[:,j].tolist(),
                    families={k:v[:,j].tolist() for k,v in families.items()})
        if metric=='call':continue
        for a,b in PAIRS:
            key=b+' minus '+a
            diff=values[:,:,names.index(b)]-values[:,:,names.index(a)]
            pairs.setdefault(key,{})[metric]=paired(diff,weights)
            if a in four[metric] and b in four[metric]:
                olddiff=np.array(four[metric][b])-np.array(four[metric][a])
                scales.setdefault(key,{})[metric]=dict(four=paired(olddiff,weights),nine=pairs[key][metric],
                      difference_in_differences=paired(diff-olddiff,weights))
        for label,pick in cfg['picks'].items():
            for comparator in ('Init','CE'+pick[2:],'Random-matched:'+label):
                delta=values[:,:,names.index(pick)]-values[:,:,names.index(comparator)]
                pairs.setdefault(label+' minus '+comparator,{})[metric]=paired(delta,weights)
    four_table={a:{k:dict(mean=float(np.mean(v[a])),counts=np.sum(v[a],axis=1).tolist()) for k,v in four.items()} for a in CORE+('Gemini',)}
    for a in CORE:
        scales[a+' (9B minus 4B)']={m:paired(mats[m][:,:,names.index(a)]-np.array(four[m][a]),weights) for m in four}
    return dict(n=n,sources=len(set(groups)),families={k:int(np.sum(family==k)) for k in set(family)},arms=stats,
                four_b=four_table,pairs=pairs,scale=scales)


def main(run,out):
    blind=seals(run);out.mkdir(parents=True,exist_ok=True)
    manifest=read(P1/'manifest.json')['files']
    assert digest(P1/'questions.tsv')==manifest['questions.tsv']
    with (P1/'questions.tsv').open() as f:
        old={(r['split'],int(r['seed']),r['id'],r['arm']):r for r in csv.DictReader(f,delimiter='\t')}
    with gzip.open(out/'questions.jsonl.gz','wt') as f:
        result={split:summarize(run,split,f,old) for split in ('dev','test')}
    save(out/'metrics.json',result)
    save(out/'protocol.json',dict(**read(run/'protocol.json'),routing=read(run/'heads/routing.json'),smoke_result=read(run/'smoke_gate.json')))
    save(out/'audit.json',dict(run=str(run),training=read(run/'source_freeze.json'),blind=blind,
          public_assets=read(run/'public_assets.json'),post_training_workers={str(p):digest(p) for p in sorted(Path('scripts').glob('paper_p4_*.py'))},
          heads=read(run/'train_policies_seal.json'),adapters={s:read(run/f'{s}_audit.json') for s in SEEDS},
          forward={s:{k:read(run/'scores'/str(s)/k/'seal.json') for k in ('train','dev','test')} for s in SEEDS},
          outputs={f:digest(out/f) for f in ('metrics.json','questions.jsonl.gz','protocol.json')}))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
