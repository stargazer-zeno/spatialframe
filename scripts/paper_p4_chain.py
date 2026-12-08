"""Fit and replay the scale experiment using the original gain and geometry rules.

Usage: RUN train|dev|test. Train fits three gain gates and retrains the P3a
route on source-held-out train data. Evaluation writes blind actions and endpoint
predictions, including the comparison with the corresponding frozen 4B gate.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from eval_native_gain_gate import labels,train_policy
from paper_p1_ablate import aligned,gate,text_body
from paper_p1_direct import digest,save
from paper_p1_evidence import joint,TEST,read
from paper_p4_forward import public
from paper_p3a_policy import SEEDS,KS,LAMBDAS,neighbors,utilities,points_for,action


def arm_answers(it,record,policy,evidence):
    vs=record['scores']
    raw=vs['raw'];marked=vs.get('marked',raw);crop=vs.get('crop',raw)
    outputs=[dict(shift=s,original_slot=[(s+j)%len(raw) for j in range(len(raw))],
                  direct=raw[s],marked=marked[s]) for s in range(len(raw))]
    q=joint.old.question(it,outputs)
    parent=joint.old.decisions([it],[q],policy)[0]
    decision=joint.joint.enhance(it,parent,outputs,evidence if joint.joint.eligible(it) else None)
    # Delegate the exact P1 outer-rotation logic (Base is a separate sealed arm).
    from paper_p1_ablate import decisions
    bank=dict(values=outputs,route=decision['request'],side=decision['side'],match=decision['match'],
              init=decision['agent'],geo_zero=decision['zero'])
    # The Base input below is the native single-order SFT probe and is discarded.
    ans=decisions(it,bank,dict(scores=[dict(logits=v) for v in crop]),policy,
                  dict(results=[dict(slot=int(np.argmax(v))) for v in raw]))
    del ans['Base']
    return ans,decision['request'],q.direct.features


def observed(split):
    if split=='train':
        assert digest(joint.TRAIN_PUBLIC)==joint.joint.TRAIN_SHA
        path=joint.TRAIN_PUBLIC
    elif split=='dev':
        path=joint.DEV_PUBLIC/'public_evidence.json'
        seal=read(joint.DEV_PUBLIC/'public_evidence_freeze.json')
        assert digest(path)==seal['evidence_sha256']
    else:
        path=TEST/'evidence.json'
        assert read(TEST/'blind.json')
    return {r['id']:r for r in read(path)}


def source(run,seed,split):
    root=run/'scores'/str(seed)/split
    seal=read(root/'seal.json')
    assert digest(Path(seal['rows']))==seal['sha256'] and seal['seed']==seed and seal['split']==split
    return [json.loads(l) for l in Path(seal['rows']).read_text().splitlines()]


def train(run):
    items=public('train');evidence=observed('train')
    gold=labels('train',{it['id']:len(it['options']) for it in items})
    y=np.array(['ABCD'.index(gold[it['id']]['answer']) for it in items])
    groups=[it['source_group'] for it in items]
    folds=list(gate.group_folds(groups));curves={};bank={};configs={}
    for seed in SEEDS:
        records=source(run,seed,'train')
        qs=[]
        for it,r in zip(items,records,strict=True):
            assert it['id']==r['id']
            raw=r['scores']['raw'];marked=r['scores'].get('marked',raw)
            qs.append(joint.old.question(it,[dict(direct=d,marked=m) for d,m in zip(raw,marked,strict=True)]))
        policy=train_policy(qs,gold)
        save(run/'heads'/f'{seed}.json',policy.to_dict())
        states=[];ac=[];init=[];parents=[]
        for it,r in zip(items,records,strict=True):
            pred,route,x=arm_answers(it,r,policy,evidence.get(it['id']))
            states.append([it['question'],it['options'],x])
            ac.append([pred['SFT-Cyclic'][0],pred['Always-Call'][0]]);init.append(pred['Init'][0])
            parents.append(dict(id=it['id'],predictions=pred,request=route))
        save(run/'heads'/f'train_{seed}.json',parents)
        ac=np.asarray(ac);gain=(ac[:,1]==y).astype(int)-(ac[:,0]==y)
        grids={k:np.zeros((len(items),3)) for k in KS}
        for tr,ho in folds:
            ix,sim=neighbors([states[i] for i in tr],[states[i] for i in ho])
            for k in KS:grids[k][ho]=utilities(ix,sim,gain[tr],k)
        def objective(k):
            return np.mean([np.mean((grids[k][:,0]>l)*(gain-l)) for l in (0,.01,.02,.05,.1,.15,.25,.4,.6)])
        k=max(KS,key=lambda k:(objective(k),k));u=grids[k]
        raw=np.array([r[2] for r in states]);pts=points_for(u,raw)
        configs[seed]=dict(k=k,cv_objectives={k:objective(k) for k in KS},points=pts)
        for name,pt in pts.items():
            choose=action(pt,u,raw)
            curves.setdefault(name,[]).append(dict(rate=float(choose.mean()),accuracy=float((np.where(choose,ac[:,1],ac[:,0])==y).mean()),init=float((np.asarray(init)==y).mean())))
        bank[seed]=dict(features=states,gains=gain.tolist())
    mean=lambda n,f:float(np.mean([v[f] for v in curves[n]]))
    rl=[n for n in curves if n.startswith('RL:') and float(n[3:])>=0]
    high=max(rl,key=lambda n:(mean(n,'accuracy'),-mean(n,'rate')))
    ok=[n for n in rl if mean(n,'accuracy')>=mean(high,'init')-.01]
    balanced=min(ok,key=lambda n:(mean(n,'rate'),-mean(n,'accuracy'))) if ok else high
    save(run/'heads/bank.json',bank);save(run/'heads/oof.json',curves)
    save(run/'heads/routing.json',dict(reference=digest(Path('reports/paper_p3a_routing/protocol.json')),configs=configs,
        picks={'Balanced-Pareto':balanced,'High-Accuracy':high},training='unchanged P3a five-fold selection',lambda_grid=LAMBDAS))
    save(run/'train_policies_seal.json',{p.name:digest(p) for p in sorted((run/'heads').glob('*.json'))})


def evaluate(run,split):
    items=public(split);evidence=observed(split)
    heads=run/'heads'
    assert all(digest(heads/n)==v for n,v in read(run/'train_policies_seal.json').items())
    config=read(heads/'routing.json');banks=read(heads/'bank.json');oof=read(heads/'oof.json')
    target=run/'blind'/split;target.mkdir(parents=True,exist_ok=True)
    for j,seed in enumerate(SEEDS):
        cfg=config['configs'][str(seed)]
        policy=gate.Policy.from_dict(read(heads/f'{seed}.json'))
        transferred=gate.Policy.from_dict(read(joint.OLD/str(seed)/'policy.json'))
        records=source(run,seed,split)
        rows=[];query=[]
        for it,rec in zip(items,records,strict=True):
            assert it['id']==rec['id']
            pred,route,x=arm_answers(it,rec,policy,evidence.get(it['id']))
            alt,oldroute,_=arm_answers(it,rec,transferred,evidence.get(it['id']))
            pred['Init-4B-policy']=alt['Init']
            rows.append(dict(id=it['id'],predictions=pred,request=route,transfer_request=oldroute))
            query.append([it['question'],it['options'],x])
        bank=banks[str(seed)]
        ix,sim=neighbors(bank['features'],query)
        u=utilities(ix,sim,np.array(bank['gains']),cfg['k']);raw=np.array([q[2] for q in query])
        acts=np.column_stack([action(p,u,raw) for p in cfg['points'].values()])
        random={label:(np.random.default_rng(20260920+seed).random((128,len(items)))<oof[n][j]['rate']).sum(axis=0)
                for label,n in config['picks'].items()}
        for i,r in enumerate(rows):
            r.update(bits=np.packbits(acts[i]).tobytes().hex(),random={k:int(v[i]) for k,v in random.items()})
        save(target/f'{seed}.json',rows)
    save(target/'seal.json',{str(s):digest(target/f'{s}.json') for s in SEEDS})


if __name__=='__main__':
    run=Path(sys.argv[1]);split=sys.argv[2]
    if split=='train':train(run)
    else:evaluate(run,split)
