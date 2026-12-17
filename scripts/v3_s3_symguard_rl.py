"""Train and freeze the S3 router on group-separated folds. Usage: MODE RUN [--model NAME].

geometry builds public pixel-only evidence. train fits paired policies and seals nested
OOF predictions. blind replays deployment policies on all official and intervention IDs.
"""
import argparse
import copy
import itertools
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from mirrorframe.spatial_grammar_v3 import SpatialQuerySpec, parse_spatial_query
from mirrorframe.symguard_rl_v3 import Policy, features, kinematic_2d_operator, objective, predict, semantic_order
from v3_s1_extract_and_baseline import checked, save_new
from v3_s1_recount import file_hash
from v3_s2_build_corpus import Inputs, S1, disjoint, observed_part
from v3_s3_gpu_prep import ROOT, S2, sealed

SEEDS=(20261125,20261126,20261127)
MODELS=('Qwen3.5-4B','Qwen2.5-VL-7B-Instruct')
TAUS=(.65,.75,.85)
COSTS=(0.,.12)
BIASES=(-2.,-.75,0.,.75,2.,4.)
REPORT=ROOT/'reports/v3_s3_symguard_rl'
POINTS=('CE-High','CE-Balanced','CE-Budget-Aligned','SymGuard-RL-High','SymGuard-RL-Balanced')


def inputs(split):
    key={'train':'train_release.json','eval':'eval.json','labels':'labels_release.json'}[split]
    return json.loads(checked(S2/key,sealed()['files'][key]))


def write_geometry(run):
    inp=Inputs()
    public={r['id']:r for r in inp.train+inp.eval}
    @lru_cache(128)
    def geometry(parent):
        return inp.geometry(public[parent])
    out={}
    for r in inputs('train')+inputs('eval'):
        parent=r['parent']
        public_row=public[parent]
        row=dict(public_row,question=r['question'],options=r['options'])
        spec=parse_spatial_query(row)
        spec=SpatialQuerySpec(r['frame'],r['relation'],spec.ref_entity,spec.target_entities,spec.predicate)
        if r['frame']!='F_BODY' and (r['frame'],r['relation']) not in [('F_CAM','REL_LR'),('F_CAM','REL_UD')]:
            out[r['id']]=[None,0.,['requires_3d']]
            continue
        if r['kind']=='remove':
            out[r['id']]=[None,0.,['missing_entity']]
            continue
        c=geometry(parent)
        local=c['legacy'].get(parent)
        if 'fold' in r and r['frame']=='F_CAM':
            name=re.fullmatch(r'Where is the (.+) located with respect to the camera\?',r['question'])[1]
            # Resolve S2's public derived noun against the same 2D owner and candidate boxes.
            objs=c['objects']
            def area(i):
                a,b,u,v=objs[i]['box']
                return (u-a)*(v-b)
            owner=max(range(len(objs)),key=area)
            term=name.split(' of the largest ')[0]
            box=None
            if ' of the largest ' in name:
                for cand in sorted(local['candidates'],key=lambda e:-e['score']):
                    if local['owners'][cand['owner_index']]==owner and cand['score']>=.55:
                        category='animal' if name.endswith('animal') else 'human'
                        if observed_part(cand,category)==term:
                            box=cand['box']
                            break
            else:
                others=sorted([i for i in range(len(objs)) if i!=owner and disjoint(objs[i]['box'],objs[owner]['box'])],key=area)
                ordinal=name.split(' other ')[0]
                rank={'second smallest':1,'third smallest':2,'fourth smallest':3,'fifth smallest':4}.get(ordinal,0)
                if rank<len(others):
                    box=objs[others[rank]]['box']
            c=dict(size=c['size'],legacy={},objects=[dict(box=box)],detections={name:[0] if box else []})
            spec=SpatialQuerySpec('F_CAM',r['relation'],'camera',(name,))
        elif local and r['kind'] in ('side_flip','wrong_box') and local['scores']:
            loc=copy.deepcopy(local)
            j=int(np.argmax(loc['scores']))
            cand=loc['candidates'][j]
            if r['kind']=='wrong_box':
                ids=[i for i,b in enumerate(loc['candidates']) if disjoint(cand['box'],b['box']) and loc['owners'][b['owner_index']] is not None]
                if ids:
                    loc['scores'][ids[0]]=max(loc['scores'])+1
            else:
                owner=loc['owners'][cand['owner_index']]
                if owner is not None:
                    a,_,b,_=c['objects'][owner]['box']
                    x,y,u,v=cand['box']
                    cand['box']=[a+b-u,y,a+b-x,v]
            c=dict(c,legacy={parent:loc})
        out[r['id']]=kinematic_2d_operator(row,[c],spec)
    save_new(run/'geometry2d.json',out)


def records(path,sha=None):
    if sha is None:
        rec=json.loads(path.with_suffix('.receipt.json').read_bytes())
        sha=rec['sha256']
    rows=list(map(json.loads,checked(path,sha).splitlines()))
    indexed={r['id']:r for r in rows}
    if len(rows)!=len(indexed):
        raise ValueError('duplicate expert IDs')
    return indexed


def expert_inputs(run,model,split,seed=None):
    train=split=='train'
    rows=inputs(split)
    dest=run/'blind'
    s2=sealed()['files']
    if train:
        raw=records(dest/('train_direct_'+model+'.jsonl'))
        dual_name='blind/oof_'+model+'.jsonl'
        direct={i:r['probabilities'] for i,r in raw.items()}
        det={}
    else:
        s1=json.loads(checked(ROOT/'reports/v3_s1_up_sympl/blind_seal.json',
                              '267af15aa481f84da648b042fe043ff81d7b418cd1df4bf2959aa18413a01b45'))['files']
        path=next(k for k in s1 if k.startswith('blind/attempts/'+model+'_'))
        raw=records(S1/path,s1[path])
        sample=json.loads((dest/'sample.json').read_bytes())
        faults=json.loads(checked(dest/'faults.json',sample['faults_sha256']))
        rows=rows+faults
        extra=records(dest/('fault_det_'+model+'.jsonl'))
        direct={r['id']:raw[r['parent']]['Direct-Cyclic']['probabilities'] for r in rows}
        det={r['id']:(extra[r['id']] if r['id'] in extra else raw[r['parent']]['SymPL-Det'])['prediction'] for r in rows}
        dual_name='blind/'+model+'_seed_'+str(seed)+'.jsonl'
    dual=records(S2/dual_name,s2[dual_name])
    if not train:
        dual.update(records(dest/Path(dual_name).name))
    if {r['id'] for r in rows}!=set(dual) or set(dual)!=set(direct):
        raise ValueError('expert coverage mismatch')
    geo=json.loads((run/'geometry2d.json').read_bytes())
    return rows,direct,dual,geo,det


def datasets(bundle,kmax,taus):
    rows,direct,dual,geo,_=bundle
    out={}
    for tau in taus:
        items=[features(r,direct[r['id']],dual[r['id']]['logits'],
                        geo.get(r['id'],(None,0.,('requires_3d',))),kmax,tau) for r in rows]
        out[tau]={}
        for key in items[0]:
            a=np.asarray([x[key] for x in items])
            out[tau][key]=torch.from_numpy(a.astype(np.float32) if a.dtype==np.float64 else a)
    return out


def take(d,indices):
    return {k:v[indices] for k,v in d.items()}


def fit(d,y,idx,seed,method,cost):
    torch.manual_seed(seed)
    net=Policy(d)
    opt=torch.optim.Adam(net.parameters(),lr=.008)
    rng=np.random.default_rng(seed)
    for _ in range(6):
        order=rng.permutation(idx)
        for start in range(0,len(order),256):
            batch=order[start:start+256]
            opt.zero_grad()
            loss=objective(net,take(d,batch),y[batch],method,cost)
            loss.backward()
            opt.step()
    return net.eval()


def metrics(pred,y,clean,c):
    return [float(np.mean(pred[clean]==y[clean])),float(np.mean(pred[~clean]==y[~clean])),float(np.mean(c[clean]))]


def select(table):
    picks={}
    for method,prefix in [('RL','SymGuard-RL'),('CE','CE')]:
        candidates=[k for k in table if k[0]==method]
        def score(k):
            clean,fault,cost=table[k]
            return ((clean+fault)/2,clean,-cost,-abs(k[1]-.75))
        high=max((k for k in candidates if k[2]==0),key=score)
        balanced=min((k for k in candidates if table[k][0]>=table[high][0]-.0075),
                     key=lambda k:(table[k][2],-score(k)[0],abs(k[1]-.75)))
        picks[prefix+'-High']=high
        picks[prefix+'-Balanced']=balanced
    target=table[picks['SymGuard-RL-Balanced']][2]
    picks['CE-Budget-Aligned']=min((k for k in table if k[0]=='CE'),
                                    key=lambda k:(abs(table[k][2]-target),-sum(table[k][:2])))
    return picks


def kmaximum():
    return max(len(r['options']) for split in ('train','eval') for r in inputs(split))


def pack(prediction):
    p,a,e,c=prediction
    return np.stack([p,a,e,np.rint(c*100).astype(int)],1).astype(np.int16)


def baseline(bundle):
    from mirrorframe.symguard_rl_v3 import cyclic
    rows,direct,dual,geo,det=bundle
    out=defaultdict(list)
    for r in rows:
        uid=r['id']
        order=semantic_order(r['options'])
        def winner(p):
            return order[np.argmax(p[order])]
        raw=winner(np.mean(direct[uid],axis=0))
        g2=geo.get(uid,(None,))[0]
        for key,p,a,c in [('Direct-Cyclic',raw,0,0),('Kinematic-2D-Geo',g2,1,25),
                          ('UP-SymPL-Geo',r['proposal'],2,60),
                          ('S2-Dual-Stream',winner(cyclic(dual[uid]['logits'],1).mean(0)),2,100)]:
            out[key].append([-1 if p is None else p,a,0,c])
        if det:
            out['SymPL-Det'].append([det[uid],2,0,100])
    return {k:np.array(v,dtype=np.int16) for k,v in out.items()}


def train(run,model):
    bundle=expert_inputs(run,model,'train')
    rows=bundle[0]
    folds=np.array([r['fold'] for r in rows])
    if set(folds)!=set(range(5)) or len({(r['source_group'],r['fold']) for r in rows})!=len({r['source_group'] for r in rows}):
        raise ValueError('non-disjoint source groups')
    labels=inputs('labels')
    original=np.array([labels[r['id']] for r in rows])
    y=torch.tensor([int(np.argsort(semantic_order(r['options']))[v]) for r,v in zip(rows,original)])
    d=datasets(bundle,kmaximum(),TAUS)
    clean=np.array([r['kind']=='clean' for r in rows])
    for seed in SEEDS:
        folder=run/'policies'/model/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        table={f:{} for f in (-1,0,1,2,3,4)}
        for tau,method,cost in itertools.product(TAUS,('RL','CE'),COSTS):
            # A pair-held model supplies both directions of the inner validation.
            grids={f:{b:np.zeros((len(rows),2)) for b in BIASES} for f in table}
            for excluded in [*(itertools.combinations(range(5),2)),*((i,) for i in range(5))]:
                keep=~np.isin(folds,excluded)
                net=fit(d[tau],y,np.flatnonzero(keep),seed,method,cost)
                for inner in excluded:
                    outer=next((v for v in excluded if v!=inner),-1)
                    test=folds==inner
                    held=take(d[tau],test)
                    for bias in BIASES:
                        p,_,_,c=predict(net,held,bias)
                        grids[outer][bias][test]=np.stack([p,c],1)
            for outer in table:
                keep=folds!=outer
                for bias in BIASES:
                    p,c=grids[outer][bias][keep].T
                    table[outer][method,tau,cost,bias]=metrics(p,original[keep],clean[keep],c)
        choices={}
        oof=baseline(bundle)
        for outer in table:
            picks=select(table[outer])
            choices[str(outer)]=dict(points=picks,grid=[[*k,*v] for k,v in table[outer].items()])
            keep=folds!=outer
            trained={}
            for label,(method,tau,cost,bias) in picks.items():
                key=method,tau,cost
                if key not in trained:
                    trained[key]=fit(d[tau],y,np.flatnonzero(keep),seed,method,cost)
                net=trained[key]
                torch.save(net.state_dict(),folder/(str(outer)+'_'+label+'.pt'))
                if outer!=-1:
                    test=~keep
                    held=take(d[tau],test)
                    pred=pack(predict(net,held,bias))
                    full=pack(predict(net,held,bias,False))
                    assert np.array_equal(pred[:,0],full[:,0])
                    oof.setdefault(label,np.empty((len(rows),4),dtype=np.int16))[test]=pred
                    if label=='SymGuard-RL-Balanced':
                        oof.setdefault(label+'-NoEarlyExit',np.empty_like(oof[label]))[test]=full
        save_new(folder/'selection.json',choices)
        np.savez_compressed(folder/'oof.npz',**oof)
        print('trained',model,seed,flush=True)


def blind(run,model):
    for seed in SEEDS:
        folder=run/'policies'/model/str(seed)
        picks=json.loads((folder/'selection.json').read_bytes())['-1']['points']
        deploy=seed if model==MODELS[0] else SEEDS[0]
        bundle=expert_inputs(run,model,'eval',deploy)
        d=datasets(bundle,kmaximum(),sorted({p[1] for p in picks.values()}))
        out=baseline(bundle)
        for label,(_,tau,_,bias) in picks.items():
            net=Policy(d[tau]).eval()
            net.load_state_dict(torch.load(folder/('-1_'+label+'.pt'),weights_only=True))
            out[label]=pack(predict(net,d[tau],bias))
            full=pack(predict(net,d[tau],bias,False))
            assert np.array_equal(full[:,0],out[label][:,0])
            if label=='SymGuard-RL-Balanced':
                out[label+'-NoEarlyExit']=full
        np.savez_compressed(folder/'blind.npz',**out)
        ids=[r['id'] for r in bundle[0]]
        assert len(set(ids))==len(ids)==14229
        save_new(run/'blind/order.json',ids)


def seal_run(run):
    folders=[run/'policies'/model/str(s) for model in MODELS for s in SEEDS]
    train_rows=inputs('train')
    evaluation=inputs('eval')
    faults=json.loads((run/'blind/faults.json').read_bytes())
    sample=json.loads((run/'blind/sample.json').read_bytes())
    ids=json.loads((run/'blind/order.json').read_bytes())
    assert ids==[r['id'] for r in evaluation+faults] and len(set(ids))==14229
    official={r['parent'] for r in evaluation if r['kind']=='clean'}
    assert len(official)==9905 and len(set(sample['ids']))==300 and set(sample['ids'])<=official
    assert len(train_rows)==4322 and len(faults)==2100
    for kind in ('azimuth_45','azimuth_90','azimuth_135','azimuth_180','depth_swap','wrong_box','remove'):
        assert {r['parent'] for r in faults if r['kind']==kind}==set(sample['ids'])
    for folder in folders:
        for name,count in [('oof.npz',4322),('blind.npz',14229)]:
            with np.load(folder/name) as data:
                expected={'Direct-Cyclic','UP-SymPL-Geo','Kinematic-2D-Geo','S2-Dual-Stream',*POINTS,
                          'SymGuard-RL-Balanced-NoEarlyExit'}
                if name=='blind.npz':
                    expected.add('SymPL-Det')
                assert set(data.files)==expected
                assert all(data[k].shape==(count,4) for k in expected)
                p=data['SymGuard-RL-Balanced']
                assert p.shape==(count,4) and np.array_equal(p[:,0],data['SymGuard-RL-Balanced-NoEarlyExit'][:,0])
    files=[run/'geometry2d.json',*(run/'blind').glob('*'),*(p for f in folders for p in f.iterdir())]
    REPORT.mkdir(exist_ok=True)
    save_new(REPORT/'seal.json',dict(run=str(run),heldout_gold_opened=False,dev_gold_opened=False,
             official=9905,dev_extra=2224,external_extra=2100,source_s2=file_hash(ROOT/'reports/v3_s2_oof_dual_stream/seal.json'),
             source_s1=file_hash(ROOT/'reports/v3_s1_up_sympl/blind_seal.json'),
             source_s0=file_hash(ROOT/'reports/v3_s0_readiness/seal.json'),
             train_order='S2 train_release.json order',eval_order='blind/order.json',
             matrix_columns=['original_option_or_minus_one','action','early_exit','cost_hundredths'],
             policy_code={name:file_hash(ROOT/name) for name in ('scripts/v3_s3_symguard_rl.py',
                          'src/mirrorframe/symguard_rl_v3.py','scripts/v3_s3_gpu_prep.py')},
             files={str(p.relative_to(run)):file_hash(p) for p in files}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['geometry','train','blind','seal'])
    parser.add_argument('run',type=Path)
    parser.add_argument('--model',choices=MODELS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode=='geometry':
        write_geometry(args.run)
    elif args.mode=='seal':
        seal_run(args.run)
    else:
        for name in [args.model] if args.model else MODELS:
            (train if args.mode=='train' else blind)(args.run,name)
