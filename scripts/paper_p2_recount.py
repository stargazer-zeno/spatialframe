"""Independently refit the held-source gate and recount P2 from sealed logits.

Usage: RUN REPORT. Uses only train gold, frozen priors and physical receipts.
Checks all transition counts, both source-bootstrap intervals and gate verdict.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from eval_native_gain_gate import labels
from paper_p1_direct import digest,save
from paper_p2_evidence import read
from native_semantic_evidence import text_body


def recount(run,out):
    items=read(run/'public_train.json')
    keys=[i['id'] for i in items]
    y=labels('train',{r['id']:len(r['options']) for r in items})
    labels_idx=np.array(['ABCD'.index(y[k]['answer']) for k in keys])
    met=read(out/'metrics.json')
    audit=read(out/'audit.json')
    assert all(digest(out/n)==h for n,h in audit['outputs'].items())
    with gzip.open(out/'questions.jsonl.gz','rt') as f:records=[json.loads(l) for l in f]
    groups,inverse=np.unique([it['group'] for it in items],return_inverse=True)
    assignment=np.empty(len(groups),int)
    assignment[np.random.default_rng(20260920).permutation(len(groups))]=np.arange(len(groups))%5
    fold=assignment[inverse]
    delta={m:[] for m in ('vanilla','circular')}
    for seed in (20261125,20261126,20261127):
        rows=[r for r in records if r['seed']==seed]
        assert [r['id'] for r in rows]==keys
        z=np.array([r['features'] for r in rows])
        eligible=np.array([r['eligible'] for r in rows])
        init=[];new=[]
        bank=read(run/f'prior_{seed}.json')
        seal=read(run/str(seed)/'seal.json')
        for i,(r,p,it) in enumerate(zip(rows,bank,items,strict=True)):
            file=run/str(seed)/'rows'/(r['id']+'.json')
            assert digest(file)==seal[file.name] and r['init']==p['init']
            raw=read(file)
            a=np.array(raw['dual']['logits'])
            prob=np.exp(a-a.max(axis=1)[:,None]);prob/=prob.sum(axis=1)[:,None]
            avg=sum(np.roll(line,j) for j,line in enumerate(prob))/len(prob)
            winner=min(np.flatnonzero(avg>=max(avg)-1e-12),key=lambda j:text_body(it['options'][j]))
            expected=[winner]*len(avg) if p['use'] else p['init']
            assert expected==r['new'] and r['gold']==labels_idx[i] and r['fold']==fold[i] and p['use']==r['eligible']
            assert raw['crop']==r['has_zoom'] and raw['original']['visual_tokens']<=raw['dual']['visual_tokens']
            for arm in ('original','dual'):
                assert all(raw[arm][k]==v for k,v in r['cost'][arm].items())
            init.append(p['init']);new.append(expected)
        base=np.array([p[0] for p in init])==labels_idx
        cand=np.array([p[0] for p in new])==labels_idx
        adoption=np.zeros(len(keys),bool)
        for f in range(5):
            train=(fold!=f)&eligible
            target=cand[train].astype(float)-base[train]
            center=z[train].mean(axis=0);scale=z[train].std(axis=0);scale[scale<1e-12]=1
            x=(z[train]-center)/scale
            coef=np.linalg.solve(x.T@x+30*np.eye(x.shape[1]),x.T@(target-target.mean()))
            held=fold==f
            value=(z[held]-center)/scale@coef+target.mean()
            assert np.allclose(value,[r['gate_value'] for r in rows if r['fold']==f],atol=1e-9)
            adoption[held]=eligible[held]&(value>.02)
        assert adoption.tolist()==[r['adopt'] for r in rows]
        for m in delta:
            if m=='circular':
                base=np.array([all(v==target for v in pred) for pred,target in zip(init,labels_idx)])
                cand=np.array([all(v==target for v in pred) for pred,target in zip(new,labels_idx)])
            oof=np.where(adoption,cand,base)
            delta[m].append(oof.astype(float)-base)
            for subset,tbl in met['per_seed'][str(seed)].items():
                select=np.array([subset=='all' or r[subset] for r in rows])
                for arm,val in [('oof',oof),('new',cand),('oracle',base|cand)]:
                    diff=val[select].astype(int)-base[select]
                    actual=[select.sum(),base[select].sum(),val[select].sum(),(diff>0).sum(),(diff<0).sum(),diff.sum()]
                    assert actual==[tbl[arm][m][k] for k in ('n','init','correct','fixed','harmed','net')]
    ci_rng=np.random.default_rng(20260920)
    diffs={m:np.bincount(inverse,weights=np.mean(data,axis=0)) for m,data in delta.items()}
    totals=np.bincount(inverse)
    draws={m:[] for m in delta}
    for _ in range(2000):
        weight=ci_rng.multinomial(len(groups),np.ones(len(groups))/len(groups))
        for m in delta:draws[m].append(weight@diffs[m]/(weight@totals))
    for m in delta:assert np.allclose(np.percentile(draws[m],[2.5,97.5]),met['paired'][m]['ci95'])
    main=np.mean(delta['vanilla'],axis=0).sum()
    focus=sum(r['focus']*(int(r['oof'][0]==r['gold'])-int(r['init'][0]==r['gold'])) for r in records)/3
    verdict='Go' if main>=30 and focus>main/2 and focus>0 else 'No-Go'
    assert verdict==met['gate']['decision'] and np.isclose(main,met['gate']['mean_net'])
    save(out/'independent_recount.json',dict(status='passed',questions=len(keys),seed_questions=len(records),
          physical_orders=sum(len(it['options']) for it in items)*3,folds=5,sources=len(groups),
          checked=['physical predictions','held-source refits','subsets','transitions','paired intervals','verdict'],
          decision=verdict,hashes=audit['outputs'],recount_sha256=digest(Path(__file__))))


if __name__=='__main__':recount(Path(sys.argv[1]),Path(sys.argv[2]))
