"""Independently replay P3a action masks and paired scores. Usage: RUN P1_RUN REPORT.

Validates frozen endpoint predictions, raw-derived policy decisions, original and
circular correctness, source-level intervals, costs and all paired transitions.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from paper_p1_direct import digest,save
from paper_p1_evidence import read
from paper_p1_metrics import GOLD


def decisions(points,u,raw):
    output=[]
    for p in points:
        t=p['threshold'];method=p['method']
        if method=='RL':answer=u[0]>t
        elif method=='CE':answer=t< -1 or t<1 and u[1 if t>=0 else 2]>.5
        elif method=='CE-budget':answer=u[1]>t
        elif method=='Entropy':answer=raw[1]>t
        elif method=='Margin':answer=raw[0]<-t
        else:raise ValueError(method)
        output.append(answer)
    return output


def replay_advantages(feature_bank,query,gains,k):
    """Independently weight the selected frozen public-feature neighbors."""
    from native_local_request_rl import encoder
    from paper_p3a_policy import matrix
    vocab=encoder([{'question':r[0]} for r in feature_bank])
    x=matrix(feature_bank,vocab)
    scores=matrix(query,vocab)@x.T
    ans=[]
    for row in scores:
        order=np.argsort(-row,kind='stable')[:k]
        weights=np.exp(12*(row[order]-row[order[0]]))
        values=gains[order]
        ans.append([np.average(v,weights=weights) for v in (values,values>0,values>=0)])
    return np.asarray(ans)


def recount(run,p1,out):
    m=read(out/'metrics.json');cfg=read(out/'protocol.json');cols=read(out/'columns.json')
    assert digest(out/'protocol.json')==read(out/'protocol_seal.json')['protocol.json']
    with gzip.open(out/'questions.jsonl.gz','rt') as f:allrows=[json.loads(l) for l in f]
    summary={}
    for split,table in m.items():
        ys={r['id']:ord(r['answer'])-65 for r in map(json.loads,(GOLD/(('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
        names=list(table);data=[];cost=[]
        for seed in cfg['seeds']:
            rows=[r for r in allrows if r['split']==split and r['seed']==seed]
            root=p1/'ablations'/str(seed)
            assert digest(root/(split+'.json'))==read(root/'seal.json')[split]
            orig=read(root/(split+'.json'));n=len(rows)
            from paper_p1_direct import INPUT
            from paper_p1_ablate import gate
            public=read(INPUT/(split+'.json'))
            bank_path=p1/'ablation_inputs'/str(seed)/(split+'.json')
            assert digest(bank_path)==read(p1/'ablation_inputs/seal.json')[str(bank_path.relative_to(p1))]
            query=[]
            for it,v,r in zip(public,read(bank_path),rows,strict=True):
                assert it['id']==v['id']==r['id']
                original=gate.rotations([rot['direct'] for rot in v['values']]).features
                assert np.allclose(original,r['public_features'])
                query.append((it['question'],it['options'],original))
            model=read(run/'bank.json')[str(seed)]
            replay=replay_advantages(model['features'],query,np.array(model['gains']),cfg['configs'][str(seed)]['k'])
            assert np.allclose(replay,[r['local_advantage'] for r in rows],rtol=0,atol=1e-12)
            points=[cfg['configs'][str(seed)]['points'][name] for name in cols]
            parts=[];res=[];g=[]
            for r,v in zip(rows,orig,strict=True):
                g.append(r['group'])
                y=ys[r['id']]
                assert r['id']==v['id'] and r['gold']==y
                skip,call=r['skip'],r['call']
                assert skip==v['predictions']['SFT-Cyclic'] and call==v['predictions']['Always-Call']
                acts=decisions(points,r['local_advantage'],r['public_features'])
                assert np.packbits(acts).tobytes().hex()==r['bits']
                acts=np.array(acts+[0,1,v['request'],r['random']['Balanced-Pareto']/128,r['random']['High-Accuracy']/128])
                a,b=np.array(skip)==y,np.array(call)==y
                parts.append([acts,(1-acts)*a[0]+acts*b[0],(1-acts)*a.all()+acts*b.all()])
                c=r['cost'];res.append([c['raw']+acts*(c['reader']+c['tool']),acts*c['api'],acts*c['tokens']])
            data.append(parts);cost.append(np.mean(res,axis=0))
        d=np.array(data);resources=np.mean(cost,axis=0)
        unique,ii=np.unique(g,return_inverse=True)
        counts=np.random.default_rng(20260920).multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
        den=counts@np.bincount(ii)
        draws={}
        for j,metric in enumerate(('call_rate','vanilla','circular')):
            v=d[:,:,j,:]
            group_values=np.zeros((len(unique),len(names)));np.add.at(group_values,ii,v.mean(axis=0))
            draws[metric]=(counts@group_values)/den[:,None]
            for k,name in enumerate(names):
                rec=table[name]
                if j==0:
                    assert np.isclose(rec['call_rate'],v[:,:,k].mean())
                    assert np.allclose(resources[:,k],[rec[t] for t in ('latency_s','api_requests','api_tokens')])
                    continue
                assert np.allclose(rec[metric]['correct'],v[:,:,k].sum(axis=1))
                assert np.allclose(rec[metric]['ci95'],np.percentile(draws[metric][:,k],[2.5,97.5]))
                for pair in rec['comparisons'].values():
                    ref=names.index(pair['reference'])
                    diff=v[:,:,k]-v[:,:,ref];p=pair[metric]
                    assert np.allclose(p['fixed'],np.clip(diff,0,None).sum(axis=1))
                    assert np.allclose(p['harmed'],np.clip(-diff,0,None).sum(axis=1))
                    assert np.allclose(p['ci95'],np.percentile(draws[metric][:,k]-draws[metric][:,ref],[2.5,97.5]))
        summary[split]=dict(n=n,source_groups=len(unique),points=len(names),seed_rows=3*n)
    save(out/'independent_recount.json',dict(status='passed',split_checks=summary,worker=digest(Path(__file__)),
        hashes={n:digest(out/n) for n in ('questions.jsonl.gz','metrics.json','protocol.json','pareto_points.json')}))


if __name__=='__main__':recount(*map(Path,sys.argv[1:]))
