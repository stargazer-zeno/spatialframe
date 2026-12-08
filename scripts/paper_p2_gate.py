"""Score sealed P2 train predictions using five source-held-out folds. Usage: RUN OUT.

Fits a fixed linear ridge gate on other-source training examples, and writes
deployable coefficients, fold counts, paired intervals and compact per-item data.
"""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from eval_native_gain_gate import labels
from native_chain_scores import SEEDS
from paper_p1_ablate import gate
from paper_p1_direct import digest,save
from paper_p2_evidence import read

FEATURES=('raw_margin','raw_entropy','raw_votes','raw_js','animal4','animal2','fallback','hard_missing',
          'has_box','has_rank','rank_count','rank_gap','left_right_distance','envelope_margin','shoulder_orientation',
          'box_cx','box_cy','box_width','box_height','overlap','owner_ambiguous','low_confidence')


def features(item,p):
    g=item['geo'];box=g['box'] or [0,0,0,0]
    return list(p['raw_features'])+[item['family']=='animal4',item['family']=='animal2',p['called_fallback'],p['missing'],
        bool(g['box']),bool(g['rank']),len(g['rank']),g['gap'] or 0,g['distance_margin'] or 0,g['envelope_margin'] or 0,
        g['orientation'] or 0,*(g['center'] or [0,0]),box[2]-box[0],box[3]-box[1],
        *[k in g['flags'] for k in ('multi_limb_overlap','owner_ambiguous','low_confidence')]]


def fit_gate(rows,folds):
    x=np.array([r['features'] for r in rows],float)
    assert x.shape==(len(rows),len(FEATURES)) and np.isfinite(x).all()
    y=np.array([int(r['new'][0]==r['gold'])-int(r['init'][0]==r['gold']) for r in rows])
    eligible=np.array([r['eligible'] for r in rows])
    models=[]
    for f,(tr,held) in enumerate(folds):
        assert not {rows[i]['group'] for i in tr}&{rows[i]['group'] for i in held}
        train=tr[eligible[tr]]
        center=x[train].mean(axis=0)
        scale=x[train].std(axis=0)
        scale[scale<1e-12]=1.
        standardized=(x[train]-center)/scale
        u,singular,vt=np.linalg.svd(standardized,full_matrices=False)
        intercept=float(y[train].mean())
        coef=vt.T@((singular/(singular**2+30.))*(u.T@(y[train]-intercept)))
        pred=(x[held]-center)/scale@coef+intercept
        for i,value in zip(held,pred,strict=True):
            r=rows[i]
            r.update(fold=f,gate_value=float(value),adopt=bool(r['eligible'] and value>.02))
            r['oof']=r['new'] if r['adopt'] else r['init']
        models.append(dict(fold=f,training=len(train),held=len(held),mean=center.tolist(),scale=scale.tolist(),
                           coef=coef.tolist(),intercept=intercept))
    return models


def write_gz(path,rows):
    import io
    with path.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as compressed,io.TextIOWrapper(compressed,encoding='utf8') as stream:
        for r in rows:stream.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')


def compare(rows,subset,arm,circular):
    data=[r for r in rows if subset=='all' or r[subset]]
    def correct(p,g):return int(all(x==g for x in p) if circular else p[0]==g)
    base=np.array([correct(r['init'],r['gold']) for r in data])
    candidate=np.array([correct(r['new' if arm=='oracle' else arm],r['gold']) for r in data])
    if arm=='oracle':candidate=np.maximum(base,candidate)
    diff=candidate-base
    return dict(n=len(data),init=int(base.sum()),correct=int(candidate.sum()),fixed=int((diff>0).sum()),
                harmed=int((diff<0).sum()),net=int(diff.sum()))


def main(run,out):
    out.mkdir(exist_ok=True,parents=True)
    inputs=read(run/'public_seal.json')
    assert all(digest(run/n)==h for n,h in inputs.items())
    items=read(run/'public_train.json')
    # Verify complete sealed blinded inference BEFORE reading the train answers.
    receipts={}
    for seed in SEEDS:
        folder=run/str(seed)
        hashes=read(folder/'seal.json')
        assert set(hashes)=={it['id']+'.json' for it in items}
        assert all(digest(folder/'rows'/n)==h for n,h in hashes.items())
        receipts[seed]=dict(identity=read(folder/'identity.json'),seal=digest(folder/'seal.json'))
    gold=labels('train',{r['id']:len(r['options']) for r in items})
    groups=[r['group'] for r in items]
    folds=list(gate.group_folds(groups))
    metrics={};models={};records=[]
    for seed in SEEDS:
        rows=[]
        for it,p in zip(items,read(run/f'prior_{seed}.json'),strict=True):
            d=read(run/str(seed)/'rows'/(it['id']+'.json'))
            assert it['id']==p['id']==d['id'] and d['seed']==seed
            arm={k:{t:v for t,v in d[k].items() if t!='logits'} for k in ('original','dual')}
            rows.append(dict(id=it['id'],seed=seed,group=it['group'],gold='ABCD'.index(gold[it['id']]['answer']),
                eligible=p['use'],family=it['family'],animal4=it['family']=='animal4',called_fallback=p['called_fallback'],
                missing=p['missing'],focus=p['called_fallback'] or it['family']=='animal4',has_zoom=d['crop'],
                delta_cost={k:arm['dual'][k]-arm['original'][k] for k in ('visual_tokens','input_tokens','gpu_ms','peak_allocated_bytes')},
                init=p['init'],new=d['predictions'],physical_single=d['single_order'],features=features(it,p),cost=arm))
        models[seed]=fit_gate(rows,folds)
        records+=rows
        metrics[seed]={s:{a:{m:compare(rows,s,a,m=='circular') for m in ('vanilla','circular')}
                  for a in ('new','oracle','oof')} for s in ('all','called_fallback','missing','animal4','focus')}
    single_order={}
    for seed in SEEDS:
        selected=[r for r in records if r['seed']==seed]
        single_order[seed]={}
        for name in ('physical_candidate','oof_physical'):
            answers=[r['physical_single'] if r['eligible' if name=='physical_candidate' else 'adopt'] else r['init'] for r in selected]
            single_order[seed][name]=dict(vanilla=sum(p[0]==r['gold'] for p,r in zip(answers,selected)),
                circular=sum(all(v==r['gold'] for v in p) for p,r in zip(answers,selected)))
    write_gz(out/'questions.jsonl.gz',records)
    write_gz(out/'geometry.jsonl.gz',({k:v for k,v in it.items() if k in ('id','geo','image_sha256')} for it in items))
    save(out/'gate_models.json',dict(features=FEATURES,models=models))
    cost={}
    for key in ('visual_tokens','input_tokens','gpu_ms','peak_allocated_bytes'):
        values=np.array([[r['cost'][arm][key] for arm in ('original','dual')] for r in records])
        cost[key]=dict(original_mean=float(values[:,0].mean()),dual_mean=float(values[:,1].mean()),
                       mean_delta=float(np.diff(values,axis=1).mean()),max_original=float(values[:,0].max()),
                       max_dual=float(values[:,1].max()),total_delta=float(np.diff(values,axis=1).sum()))
    # Resample complete sources jointly across seeds. Recompute the accuracy denominator each draw.
    unique,ix=np.unique(groups,return_inverse=True)
    den=np.bincount(ix)
    rng=np.random.default_rng(20260920)
    mult=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    intervals={}
    for metric in ('vanilla','circular'):
        def correct(r,key):
            return int(all(v==r['gold'] for v in r[key]) if metric=='circular' else r[key][0]==r['gold'])
        net=np.array([correct(r,'oof')-correct(r,'init') for r in records]).reshape(3,len(items)).mean(axis=0)
        draws=(mult@np.bincount(ix,weights=net))/(mult@den)
        intervals[metric]=dict(accuracy_delta=float(net.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())
    n=np.mean([metrics[s]['all']['oof']['vanilla']['net'] for s in SEEDS])
    focus=np.mean([metrics[s]['focus']['oof']['vanilla']['net'] for s in SEEDS])
    passed=n>=30 and focus>0 and focus>n/2
    audit=dict(decision='Go' if passed else 'No-Go',mean_net=float(n),focus_mean_net=float(focus),
               threshold=30,folds=[dict(fold=f,questions=len(te),groups=len({groups[i] for i in te}),
                   net=[sum((int(r['oof'][0]==r['gold'])-int(r['init'][0]==r['gold'])) for r in records if r['seed']==s and r['fold']==f) for s in SEEDS]) for f,(_,te) in enumerate(folds)])
    save(out/'metrics.json',dict(n=len(items),groups=len(unique),per_seed=metrics,physical_order_sensitivity=single_order,paired=intervals,cost=cost,gate=audit))
    save(out/'audit.json',dict(run=str(run),public_inputs=inputs,receipts=receipts,protocol=read(run/'protocol.json'),
        outputs={n:digest(out/n) for n in ('metrics.json','questions.jsonl.gz','geometry.jsonl.gz','gate_models.json')}))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
