"""CPU replay of frozen v3 experts for E01–03/E08. Run with an unused OUTPUT directory.

Pin imports and all old run paths to the v3 NAS checkout. Only the output directory
receives new arrays and metrics. Gold enters the eval path only for scoring.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

V3 = Path('/root/nas/spatialframe_tasks/symguard-v3')
sys.path[:0] = [str(V3/'scripts'), str(V3/'src')]
import v3_s4_evaluate as s
import v3_s3_symguard_rl as train
import mirrorframe.symguard_rl_v3 as policy

SEAL = '41af21cae72439bae5f0a97a3885b20aed160aee0c4b295ee736f67c39ab202a'
LR = '3DSRBench/orientation_on_the_left'
FRONT = '3DSRBench/orientation_in_front_of'
CE = 'CE-Budget-Aligned'


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def inputs():
    if s.ROOT != V3:
        raise ValueError('Expected original v3 scripts')
    seal_path = s.REPORT/'seal.json'
    s.verify(seal_path, SEAL)
    seal = read(seal_path)
    idx = Path(seal['run'])/'unit_index.json'
    s.verify(idx, seal['derived'][idx.name])
    s.verify(s.REPORT/'metrics.json', seal['reports']['metrics.json'])
    public, gold = s.load_sources()
    cells = read(idx)
    ids = read(s.S3/'blind/order.json')
    axes = {}
    for name in ['Micro9349', *s.BASES[:-1], LR, FRONT, 'CV-Bench/multi_instance_ambiguous']:
        pairs = [p for [p] in cells[name]]
        if not all(ids[i] == u+'-clean' for i,u in pairs):
            raise ValueError(name)
        axes[name] = np.array([i for i,u in pairs])
    if len(set(axes['Micro9349'])) != 9349:
        raise ValueError('bad index')
    return public, gold, axes


def head(folder, fold, d, picks):
    _, tau, _, bias = picks[str(fold)]['points'][s.BAL]
    net = policy.Policy(d[tau])
    net.load_state_dict(torch.load(folder/f'{fold}_{s.BAL}.pt', map_location='cpu', weights_only=True))
    return net.eval(), d[tau], bias


def scopes(rows):
    # E02 requires a usable proposal. Missing or unsupported cases stay locked.
    invalid = np.array([r['frame']!='F_BODY' and (r['proposal'] is None or
                       bool(s.INVALID.intersection(r['flags']))) for r in rows])
    multi = np.array([r['proposal'] is not None and
                      s.INVALID.intersection(r['flags'])=={'multi_instance_ambiguous'}
                      for r in rows])
    return {'E01':invalid, 'E02':invalid & multi}


def relax(net, d, bias, scope, base, dual):
    # Relax both singleton answer mask and its computational shortcut.
    m, e = d['mask2'].clone(), d['exit'].clone()
    m[scope] = d['order'][scope]>=0
    e[scope] = -1
    free = train.pack(policy.predict(net,dict(d,mask2=m,exit=e),bias))
    used = scope & (base[:,1]==2)
    np.testing.assert_array_equal(free[~used],base[~used])
    if not (np.all(base[used,2]==1) and np.all(free[used,2]==0)):
        raise ValueError('unexpected exit')
    replace = base.copy()
    replace[used] = dual[used]
    return free,replace


def outcomes(net,d):
    # Original option indices. Predict each action independent of the route.
    with torch.no_grad():
        slots = [d['raw']]+[net.answer(d,i,slice(None)).argmax(1) for i in (1,2)]
        scores = d['order'].gather(1,torch.stack(slots,1)).numpy()
        costs = np.tile([0,25,100],(len(scores),1))
        costs[d['exit'].numpy()>=0,2] = 60
    return scores,costs


def oof_targets(folder,picks,rows,ds,labels):
    folds = np.array([r['fold'] for r in rows])
    if set(folds)!=set(range(5)) or len({(r['source_group'],r['fold']) for r in rows})!=len({r['source_group'] for r in rows}):
        raise ValueError('fold integrity')
    values = np.empty((len(rows),3),np.float32)
    for f in range(5):
        net,d,_ = head(folder,f,ds,picks)
        sub = folds==f
        pred,cost = outcomes(net,train.take(d,sub))
        values[sub] = (pred==labels[sub,None]).astype(float)-.12*cost/100
    return torch.tensor(values)


def router_inputs(d,rows):
    # v3 pre = cyclic statistics (4), size (1), frame (4), relation, text bits (6).
    x = d['pre'].float()
    text = torch.zeros((len(rows),256))
    for i,r in enumerate(rows):
        for word in r['question'].casefold().split():
            text[i,hashlib.sha256(word.encode()).digest()[0]] = 1.
    return {'Frame':x[:,5:9], 'Question':text, 'Soft':x, 'Hard':x, 'Utility':x}


def fit_router(x,u,kind,seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1],16),torch.nn.Tanh(),torch.nn.Linear(16,3))
    opt = torch.optim.Adam(net.parameters(), lr=.008)
    rng = np.random.default_rng(seed)
    target = u.argmax(1) if kind=='Hard' else (u/.1).softmax(1)
    for _ in range(6):
        for batch in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/256))):
            z = net(x[batch])
            if kind=='Utility':
                loss = torch.nn.functional.mse_loss(z,u[batch])
            else:
                loss = torch.nn.functional.cross_entropy(z,target[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def score(model, stacks, axes, rows, pub, gold):
    summary = {}
    ref = read(s.REPORT/'metrics.json')[model]['cells']
    for key,ix in axes.items():
        ids = [rows[i]['parent'] for i in ix]
        y = np.array([gold[u]['answer_index'] for u in ids])
        groups = [pub[u]['source_group'] for u in ids]
        hits = {k:v[:,ix,0]==y[None,:] for k,v in stacks.items()}
        for k in (s.BAL,s.DIRECT,s.DUAL,s.GEO,CE):
            if hits[k].sum()!=ref[key]['methods'][k]['correct']:
                raise ValueError((model,k,key))
        hits['E03-Oracle'] = hits[s.DIRECT]|hits[s.DUAL]|hits[s.GEO]
        base = hits[s.BAL]
        delta = np.stack([h.mean(0)-base.mean(0) for h in hits.values()],1)
        ci = s.ci_matrix(delta,groups)
        result = {}
        for (k,h),interval in zip(hits.items(),ci):
            item = dict(acc=float(h.mean()),seeds=h.mean(1).tolist(),delta=float(h.mean()-base.mean()),
                        ci=interval.tolist(),fix=int((h & ~base).sum()),harm=int((~h & base).sum()))
            if k in stacks:
                a = stacks[k][:,ix]
                item.update(cost=float(a[:,:,3].mean()/100),actions=np.bincount(a[:,:,1].ravel(),minlength=3).tolist())
            result[k]=item
        summary[key]=dict(n=len(ix),groups=len(set(groups)),methods=result)
    return summary


def neutral_context(d,rows):
    """Remove task hints from router and scoring features, holding cached observations fixed."""
    out = dict(d)
    for k in ('pre','post1','post2'):
        out[k] = d[k].clone()
    ctx = []
    for r in rows:
        spec = policy.parse_spatial_query(dict(question=r['question'],options=r['options'],
                                               benchmark='',subset=''))
        ctx.append([spec.frame==f for f in policy.FRAMES]+[spec.relation==a for a in policy.RELATIONS])
    ctx = torch.tensor(ctx,dtype=d['pre'].dtype)
    out['pre'][:,5:-6] = ctx
    for k in ('post1','post2'):
        out[k][:,:,-ctx.shape[1]:] = ctx[:,None,:] * (d['order']>=0)[:,:,None]
    return out


def replay(out):
    pub,gold,axes = inputs()
    torch.set_num_threads(1)
    labels = train.inputs('labels')
    order = read(s.S3/'blind/order.json')
    np.savez_compressed(out/'axes.npz',ids=order,**axes)
    for model in s.MODELS:
        bundle = train.expert_inputs(s.S3,model,'train')
        train_rows = bundle[0]
        ds = train.datasets(bundle,4,train.TAUS)
        y = np.array([labels[r['id']] for r in train_rows])
        xs = router_inputs(ds[train.TAUS[0]],train_rows)
        all_runs = []
        for seed in s.SEEDS:
            print(model,seed,flush=True)
            folder = s.S3/'policies'/model/str(seed)
            picks = read(folder/'selection.json')
            tau = picks['-1']['points'][s.BAL][1]
            deploy = seed if model==train.MODELS[0] else s.SEEDS[0]
            b = train.expert_inputs(s.S3,model,'eval',deploy)
            rows = b[0]
            if [r['id'] for r in rows]!=order:
                raise ValueError('eval order')
            net,d,bias = head(folder,-1,train.datasets(b,4,[tau]),picks)
            with np.load(folder/'blind.npz') as z:
                a = {key:z[key] for key in (s.BAL,s.DUAL,s.GEO,s.DIRECT,CE)}
            np.testing.assert_array_equal(train.pack(policy.predict(net,d,bias)),a[s.BAL])
            for label,scope in scopes(rows).items():
                a[label],a[label+'-Dual'] = relax(net,d,bias,scope,a[s.BAL],a[s.DUAL])
            # Post-hoc control after inspecting E02: restrict relaxation to observer-relative items.
            allow = np.array([r['frame']=='F_ALLO' for r in rows])
            a['Probe-Allo'] = np.where(allow[:,None],a['E02'],a[s.BAL])
            neutral = neutral_context(d,rows)
            a['E07-Context'] = train.pack(policy.predict(net,neutral,bias))
            u = oof_targets(folder,picks,train_rows,ds,y)
            options,costs = outcomes(net,d)
            for k,x in router_inputs(d,rows).items():
                router = fit_router(xs[k],u,k,seed)
                with torch.no_grad():
                    action = router(x).argmax(1).numpy()
                ix = np.arange(len(rows)),action
                cost = costs[ix]
                a['E08-'+k] = np.stack([options[ix],action,cost==60,cost],1).astype(np.int16)
            all_runs.append(a)
        stacks = {k:np.stack([v[k] for v in all_runs]) for k in all_runs[0]}
        np.savez_compressed(out/(model+'.npz'),**stacks)
        write(out/(model+'.json'),score(model,stacks,axes,rows,pub,gold))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=False)
    replay(dest)
