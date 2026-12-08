"""Score sealed binary routes with paired source bootstrap and resource accounting.

Usage: RUN P1_RUN REPORT. Writes protocol, metrics, frontiers and question-level
actions, both counterfactual predictions, costs, scores and random replay counts.
"""
import gzip
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from paper_p1_direct import INPUT,digest,save
from paper_p1_evidence import read
from paper_p1_metrics import GOLD
from paper_p3a_policy import SEEDS
from paper_p3a_resources import dev_cost,projected_cost


def packed_actions(rows,n):
    bits=np.array([np.frombuffer(bytes.fromhex(r['bits']),dtype=np.uint8) for r in rows])
    core=np.unpackbits(bits,axis=1)[:,:n]
    extra=np.array([[0,1,r['init_call'],r['random']['Balanced-Pareto']/128,r['random']['High-Accuracy']/128] for r in rows])
    return np.column_stack((core,extra))


def interval(x):
    return np.quantile(x,[.025,.975],axis=0).T.tolist()


def compare(values,draws,j,k):
    d=values[:,:,j]-values[:,:,k]
    return dict(delta=float(d.mean()),ci95=interval(draws[:,j]-draws[:,k]),
                fixed=np.maximum(d,0).sum(axis=1).tolist(),harmed=np.maximum(-d,0).sum(axis=1).tolist())


def frontier(table,axis):
    best=-1;keep=[]
    for name in sorted(table,key=lambda n:(table[n][axis],-table[n]['vanilla']['mean'],n)):
        v=table[name]['vanilla']['mean']
        if v>best+1e-12:keep.append(name);best=v
    return keep


def score(run,p1,out):
    seal=read(run/'blind_seal.json')
    assert all(digest(run/n)==h for n,h in seal.items())
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(run/'protocol.json');oof=read(run/'oof.json')
    for n in ('protocol.json','protocol_seal.json','columns.json','blind_seal.json','oof.json'):shutil.copyfile(run/n,out/n)
    columns=read(run/'columns.json')
    names=columns+['Always-Skip','Always-Call','Init','Random:Balanced-Pareto','Random:High-Accuracy']
    metrics={};fronts={}
    dev={}
    with gzip.open(out/'questions.jsonl.gz','wt') as archive:
        for split in ('dev','test'):
            inputs=read(INPUT/(split+'.json'))
            ymap={r['id']:ord(r['answer'])-65 for r in map(json.loads,(GOLD/(('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
            y=np.array([ymap[it['id']] for it in inputs])
            with gzip.open(run/(split+'_blind.jsonl.gz'),'rt') as f:rows=[json.loads(l) for l in f]
            rate=[];pred={'vanilla':[],'circular':[]};costs=[]
            for seed in SEEDS:
                subset=[r for r in rows if r['seed']==seed]
                assert [r['id'] for r in subset]==[it['id'] for it in inputs]
                acts=packed_actions(subset,len(columns));rate.append(acts)
                if split=='dev':
                    dev[seed]=dev_cost(p1,seed);cost=dev[seed][1]
                else:cost=projected_cost(inputs,*dev[seed])
                for r,t,gold in zip(subset,cost,y,strict=True):
                    r.update(cost=t,gold=int(gold))
                    archive.write(json.dumps(r,separators=(',',':'))+'\n')
                c=np.array([[t['raw'],t['tool']+t['reader'],t['api'],t['tokens'],float(t.get('reader_estimated') or t.get('tool_estimated') or split=='test')] for t in cost])
                costs.append(np.vstack([c[:,0].mean()+c[:,1]@acts/len(c),*(c[:,k]@acts/len(c) for k in (2,3,4))]))
                for m in pred:
                    def hit(r,arm,g):
                        return float(r[arm][0]==g if m=='vanilla' else all(x==g for x in r[arm]))
                    skip=np.array([hit(r,'skip',g) for r,g in zip(subset,y)])[:,None]
                    call=np.array([hit(r,'call',g) for r,g in zip(subset,y)])[:,None]
                    pred[m].append(skip+(call-skip)*acts)
            pred={k:np.stack(v) for k,v in pred.items()}
            rate=np.stack(rate);costs=np.mean(costs,axis=0)
            unique,idx=np.unique([it['source_group'] for it in inputs],return_inverse=True)
            w=np.random.default_rng(20260920).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
            weights=w[:,idx].astype(float);weights/=weights.sum(axis=1)[:,None]
            draws={k:weights@v.mean(axis=0) for k,v in pred.items()}
            bounds={k:interval(v) for k,v in draws.items()}
            table={}
            def oof_rate(n):
                return float(np.mean([v['rate'] for v in oof[n]]))
            for j,name in enumerate(names):
                t=dict(call_rate=float(rate[:,:,j].mean()),per_seed_calls=rate[:,:,j].sum(axis=1).tolist(),
                    latency_s=float(costs[0,j]),api_requests=float(costs[1,j]),api_tokens=float(costs[2,j]),
                    estimated_latency_calls_per_question=float(costs[3,j]))
                for m,v in pred.items():
                    t[m]=dict(mean=float(v[:,:,j].mean()),correct=v[:,:,j].sum(axis=1).tolist(),ci95=bounds[m][j])
                refs={'Init':'Init'}
                if name in oof:
                    refs['Entropy-rate']=min((n for n in columns if n.startswith('Entropy:')),key=lambda n:abs(oof_rate(n)-oof_rate(name)))
                for label,pick in cfg['picks'].items():
                    if name!=pick:continue
                    refs['CE-same-lambda']='CE'+name[2:]
                    for arm,match in cfg['train_matched'][label].items():
                        for quantity,n in match.items():refs[arm+'-'+quantity]=n
                t['comparisons']={k:dict(reference=n,call_rate_delta=float((rate[:,:,j]-rate[:,:,names.index(n)]).mean()),
                    **{m:compare(v,draws[m],j,names.index(n)) for m,v in pred.items()}) for k,n in refs.items()}
                table[name]=t
            for t in table.values():
                for k in ('latency_s','api_requests','api_tokens','call_rate'):
                    t[k+'_saved_vs_init']=table['Init'][k]-t[k]
            metrics[split]=table
            fronts[split]={axis:{arm:frontier({n:t for n,t in table.items() if arm=='all' or n.split(':')[0]==arm},axis)
                         for arm in ('all','RL','CE','CE-budget','Entropy','Margin')} for axis in ('call_rate','latency_s')}
    save(out/'metrics.json',metrics);save(out/'pareto_points.json',fronts)


if __name__=='__main__':score(*map(Path,sys.argv[1:]))
