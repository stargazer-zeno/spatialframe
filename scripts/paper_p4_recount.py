"""Independently replay P4 core endpoints and recount all frozen routing points.

Usage: RUN REPORT. Validates raw score and adapter seals, checks physical-order
readouts against both gates, and rejoins question IDs to official answers only
after verifying both blind split seals. Recomputes counts and cluster intervals.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from mirrorframe import native_gain_gate as gate
from native_joint_evidence import eligible
from native_semantic_evidence import decide,text_body,semantic_axes
from paper_p1_direct import digest,save
from paper_p1_evidence import joint,read
from paper_p1_metrics import GOLD
from paper_p3a_recount import decisions,replay_advantages
from paper_p4_chain import observed
from paper_p4_forward import public,SEEDS


def aligned_view(logits,outer):
    n=len(logits);rows=[]
    for i in range(n):
        v=np.asarray(logits[(i+outer)%n]);p=np.exp(v-v.max());p/=p.sum()
        rows.append(np.roll(p,i))
    return gate.aligned_probabilities(np.array(rows))


def endpoint(item,scores,policy,paw):
    raw=scores['raw'];n=len(raw)
    marked=scores.get('marked');cropped=scores.get('crop',raw)
    out={k:[] for k in ('RO','R-Marked','Init','Always-Call','SFT-Single','SFT-Cyclic')}
    for s in range(n):
        order=[(i+s)%n for i in range(n)]
        opts=[item['options'][i] for i in order];texts=[text_body(o) for o in opts]
        d=aligned_view(raw,s);original=gate.public_raw_choice(d,texts)
        m=aligned_view(marked,s) if marked is not None else None
        crop=aligned_view(cropped,s) if m is not None else None
        v=gate.predict_one(policy,d,lambda:m,raw_choice=original)
        ro=gate.predict_one(policy,d,lambda:crop,raw_choice=original)
        if s==0:
            g=decide(item,d,v.request,v.accepted,lambda:(Path(item['tool_record']).read_bytes(),m))
            called=bool(g.request or eligible(item));side=g.side
            match=paw['unique_match_option'] if eligible(item) else None
        answer=order[v.pred]
        if side:
            sides=semantic_axes(opts)[1].tolist();answer=order[sides.index(1 if side=='left' else -1)]
        if match is not None:answer=match
        result=[order[ro.pred],order[v.pred],answer,answer if called or m is None else order[gate.public_raw_choice(m,texts)],
                order[int(np.argmax(raw[s]))],order[original]]
        for k,val in zip(out,result,strict=True):out[k].append(val)
    return out,called


def validate(run,out):
    metrics=read(out/'metrics.json');cfg=read(out/'protocol.json')['routing']
    audit=read(out/'audit.json')
    assert all(digest(out/n)==h for n,h in audit['outputs'].items())
    for split in ('dev','test'):
        p=run/'blind'/split/'seal.json'
        assert digest(p)==audit['blind'][split] and all(digest(p.parent/(s+'.json'))==h for s,h in read(p).items())
    with gzip.open(out/'questions.jsonl.gz','rt') as f:archive=[json.loads(l) for l in f]
    counts={}
    for split,met in metrics.items():
        items=public(split);n=len(items);paws=observed(split)
        truth={r['id']:r for r in map(json.loads,(GOLD/(('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
        names=list(met['arms']);groups=[r['source_group'] for r in items]
        unique,ix=np.unique(groups,return_inverse=True)
        mult=np.random.default_rng(20260920).multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
        den=mult@np.bincount(ix)
        matrices={k:[] for k in ('vanilla','circular','call')}
        for seed in SEEDS:
            rows=[r for r in archive if r['seed']==seed and r['split']==split]
            source=audit['forward'][str(seed)][split]
            path=Path(source['rows']);assert digest(path)==source['sha256']
            with path.open() as f:logits=[json.loads(l) for l in f]
            policy=gate.Policy.from_dict(read(run/'heads'/f'{seed}.json'))
            transfer=gate.Policy.from_dict(read(joint.OLD/str(seed)/'policy.json'))
            pts=cfg['configs'][str(seed)]['points'];grid=list(pts)
            raw=[aligned_view(v['scores']['raw'],0).features for v in logits]
            query=[[it['question'],it['options'],v] for it,v in zip(items,raw)]
            bank=read(run/'heads/bank.json')[str(seed)]
            u=replay_advantages(bank['features'],query,np.asarray(bank['gains']),cfg['configs'][str(seed)]['k'])
            data={k:[] for k in matrices}
            for i,(r,it,v) in enumerate(zip(rows,items,logits,strict=True)):
                assert r['id']==it['id']==v['id'] and r['group']==groups[i]
                y='ABCD'.index(truth[it['id']]['answer']);assert y==r['gold']
                pred,req=endpoint(it,v['scores'],policy,paws.get(it['id']))
                alt,asked=endpoint(it,v['scores'],transfer,paws.get(it['id']))
                pred['Init-4B-policy']=alt['Init']
                assert all(ans==r['predictions'][k] for k,ans in pred.items())
                hard=decisions(list(pts.values()),u[i],raw[i])
                assert np.packbits(hard).tobytes().hex()==r['bits']
                choices=dict(zip(grid,hard,strict=True))
                for label in cfg['picks']:
                    choices['Random:'+label]=r['random'][label]/128
                    choices['Random-matched:'+label]=r['random_matched'][label]/128
                c=[];a=[];b=[]
                for k in names:
                    if k in choices:
                        rate=choices[k];base=pred['SFT-Cyclic'];tool=pred['Always-Call']
                        values=[(1-rate)*float(hit(base))+rate*float(hit(tool)) for hit in (lambda seq:seq[0]==y,lambda seq:all(v==y for v in seq))]
                    else:
                        seq=r['predictions'][k]
                        rate=(k=='Always-Call' or (k in ('RO','R-Marked','Init') and req) or (k=='Init-4B-policy' and asked))
                        values=[seq[0]==y,all(v==y for v in seq)]
                    c.append(rate);a.append(values[0]);b.append(values[1])
                data['call'].append(c);data['vanilla'].append(a);data['circular'].append(b)
            for k in matrices:matrices[k].append(data[k])
        for metric,tensor in matrices.items():
            t=np.array(tensor,dtype=float)
            aggregate=np.zeros((len(unique),len(names)));np.add.at(aggregate,ix,t.mean(axis=0))
            draws=(mult@aggregate)/den[:,None]
            ci=np.percentile(draws,[2.5,97.5],axis=0)
            for j,name in enumerate(names):
                stat=met['arms'][name][metric]
                assert np.allclose(t[:,:,j].sum(axis=1),stat['counts']) and np.allclose(ci[:,j],stat['ci95'])
            if metric!='call':
                for key,values in met['pairs'].items():
                    b,a=key.split(' minus ');j=names.index(cfg['picks'].get(b,b));k=names.index(a)
                    d=t[:,:,j]-t[:,:,k]
                    v=values[metric]
                    assert np.allclose(np.maximum(d,0).sum(axis=1),v['fixed']) and np.allclose(np.maximum(-d,0).sum(axis=1),v['harmed'])
                    assert np.allclose(np.percentile(draws[:,j]-draws[:,k],[2.5,97.5]),v['ci95'])
        counts[split]=dict(n=n,source_groups=len(unique),seed_questions=n*3,arms=len(names))
    save(out/'independent_recount.json',dict(status='passed',checks=counts,outputs=audit['outputs'],worker=digest(Path(__file__))))


if __name__=='__main__':validate(Path(sys.argv[1]),Path(sys.argv[2]))
