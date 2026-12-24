"""Train CPU FrameGuard policies and seal blind endpoints. Run with a fresh RUN directory.

Inputs are public frozen physical forwards, public geometry, R0 folds and train labels.
The prepare subcommand materializes authenticated train geometry and SFT rotation banks.
"""
import argparse
from functools import lru_cache
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v2_r1_evaluate import P1, PUBLIC, geometry
from v2_r3_build_data import ROOT, R2, SEEDS, checked, digest, read, semantic, write
from v2_r3_forward_and_gate import COUNTS, R1

R3 = ROOT/'artifacts/runs/v2_r3_20261213T175950Z_pengxingchen-91'
R3_HASH = '2af3bcb542c1313757b7297bb78aa916a90f69902b0b3ef821b19408ce3416e1'
R2_HASH = 'bb7ab5cc5a1c6c1553519a734ff66955b1065dc4ac61ec976e3c3f982a935072'
TRACKS = ('local', 'hybrid')


@lru_cache(maxsize=1)
def intervention_dir():
    # Importing pure routing functions does not require the old NAS.
    return Path(read(ROOT/'reports/paper_p6_mechanisms/audit.json')['source_run'])/'intervene'


def listed(folder, name, seal):
    return checked(folder/name, seal[name])


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def public(split):
    asset = read(ROOT/'reports/paper_p4_scale_9b/audit.json')['public_assets'][split]
    return read(checked(PUBLIC/(split+'.json'), asset['public'])), asset


def prepare(run):
    from run_native_joint_evidence import OLD, score_rows
    run.mkdir(parents=True, exist_ok=False)
    items, asset = public('train')
    poses = {r['id']:r for r in read(checked(Path(asset['geometry_file']), asset['geometry_sha256']))}
    with ThreadPoolExecutor(8) as pool:
        geo = list(pool.map(lambda it: geometry(it, poses.get(it['id'], {'image_sha256':it['image_sha256']})), items))
    write(run/'train_geometry.json', geo)
    for seed in SEEDS:
        values = score_rows(OLD, 'train', items, seed)
        policy = gate.Policy.from_dict(read(OLD/str(seed)/'policy.json'))
        def fallback(it,v):
            d = gate.rotations([r['direct'] for r in v])
            m = gate.rotations([r['marked'] for r in v]) if it['observation'] else None
            return int(gate.predict_one(policy,d,lambda:m,gate.public_raw_choice(d,list(map(semantic,it['options'])))).pred)
        write(run/f'train_scores_{seed}.json', [dict(id=it['id'],values=v,fallback=fallback(it,v))
              for it,v in zip(items,values,strict=True)])
    write(run/'prepare.json',{p.name:digest(p) for p in run.glob('train*.json')})


from mirrorframe import frame_geometry_v2 as frame
from mirrorframe import native_gain_gate as gate

CONDITIONS = ('clean','flip','wrong_box','remove')
METHODS = ('SFT-Cyclic','Hard-Rule','R3-Pooled-Cyclic','CE-High','CE-Balanced',
           'CE-Budget-Aligned','RL-High','RL-Balanced')
REPORT = ROOT/'reports/v2_r4_frameguard_rl'


def cyclic(logits, temperature=1.):
    z = np.asarray(logits,dtype=float)/temperature
    if z.shape not in ((2,2),(4,4)) or not np.isfinite(z).all():
        raise ValueError('Invalid physical cyclic matrix')
    p = np.exp(z-z.max(1,keepdims=True))
    return np.stack([np.roll(v,i) for i,v in enumerate(p/p.sum(1,keepdims=True))])


def winner(p, opts):
    return min(np.flatnonzero(p.max()-p<=1e-12),key=opts.__getitem__)


def pre_features(rows, opts, question):
    import re
    avg = rows.mean(0)
    top = winner(avg,opts)
    votes = np.array([winner(r,opts)==top for r in rows])
    parts = ('hand|arm|finger|wrist','paw|leg|foot|feet|hoof','ear','eye','wing')
    name = frame.parse_reference_frame(question,opts)
    return [-sum(avg*np.log(avg))/np.log(len(opts)), np.sort(avg)[-1]-np.sort(avg)[-2],
            votes.mean(), rows.std(0).mean(),len(opts)/4,
            *[name==x for x in (frame.BODY,frame.IMAGE,frame.RELATIVE,frame.OTHER)],
            *[bool(re.search(r'\b(?:'+part+r')s?\b',question,re.I)) for part in parts]]


def candidate_votes(obs, opts):
    pairs = sorted(zip(obs['scores'],obs['candidates'],strict=True),key=lambda x:-x[0])
    votes = np.zeros(len(opts))
    best, gap, top = 0.,0.,None
    for j,(s,c) in enumerate(pairs):
        name = (c.get('anatomy') or '').replace('_',' ')
        if len(opts)==2:
            name = name.partition(' ')[0]
        i = opts.index(name) if name in opts else None
        if j==0:
            best, gap, top = s,s-pairs[1][0] if len(pairs)>1 else abs(s),i
        if i is not None:
            votes[i] += np.exp(s-best)
    return best,gap,top,votes/max(1.,votes.sum())


def axes(run,seed,split):
    items,_ = public(split)
    r3seal = read(checked(R3/'blind/seal.json',R3_HASH))
    r2seal = read(checked(ROOT/'reports/v2_r2_local_stack/seal.json',R2_HASH))
    dual = lines(listed(R3,f'blind/{seed}/{split}.jsonl',r3seal))
    local = lines(listed(R2,f'blind/4B/{seed}/{split}/rows.jsonl',r2seal))
    obs = lines(listed(R2,f'{split}/observations.jsonl',r2seal))
    if split=='train':
        cache = read(run/'prepare.json')
        raws = read(listed(run,f'train_scores_{seed}.json',cache))
        geos = read(listed(run,'train_geometry.json',cache))
        p2 = read(ROOT/'reports/paper_p2_dual_stream/audit.json')
        prior = read(listed(Path(p2['run']),f'prior_{seed}.json',p2['public_inputs']))
    else:
        freeze = read(checked(P1/'ablation_inputs/seal.json','08f912919a2f1594b58c0c84fcc6ff2eec27823e4d3d1e16d0eb56c395ddd8fc'))
        raws = read(listed(P1,f'ablation_inputs/{seed}/{split}.json',freeze))
        r1_seal = read(ROOT/'reports/v2_r1_dual_frame/seal.json')['files']
        geos = read(listed(R1,f'geometry/{split}.json',r1_seal))
        prior = read(listed(R1,f'blind/{split}/4B/{seed}.json',r1_seal))
    wrong = [None]*len(items)
    if split=='dev':
        folder = intervention_dir()/str(seed)
        wrong = lines(checked(folder/'scores.jsonl',read(folder/'seal.json')['rows']))
    joined = list(zip(items,raws,dual,local,obs,geos,prior,wrong,strict=True))
    if len(joined)!=COUNTS[split] or len({it['id'] for it in items})!=len(items):
        raise ValueError('Public coverage mismatch')
    return joined


@lru_cache(maxsize=3)
def historical_policy(seed):
    from run_native_joint_evidence import OLD
    path = OLD/str(seed)/'policy.json'
    assets = read(intervention_dir().parent/'source_freeze.json')['assets']
    return gate.Policy.from_dict(read(checked(path,assets[str(path)])))


def features(row,track,kind,seed=SEEDS[0]):
    it,raw,dual,local,obs,g,prior,wrong = row
    if any(x['id']!=it['id'] for x in row if x is not None):
        raise ValueError('Mismatched public ID')
    opts = list(map(semantic,it['options']))
    if dual['options']!=opts or dual['group']!=it['source_group'] or obs['image_sha256']!=it['image_sha256']:
        raise ValueError('Public axis mismatch')
    n = len(opts)
    rows = cyclic([v['direct'] for v in raw['values']])
    p = rows.mean(0)
    arm = track+'/'+kind
    applied = dual['applied'][arm]
    z = dual['scores'][arm]
    d = cyclic(z,2.5).mean(0)
    raw_idx = winner(p,opts)
    if track=='local':
        best,gap,top,soft = candidate_votes(obs,opts)
        idx = top if best>=3 and g['frame']==frame.BODY else None
        certain = idx is not None
        fallback = raw_idx
        hard = local['vote']
        marked = cyclic(local['logits']).mean(0)
        margin = gap
        flags = []
    else:
        best,gap,top,soft = 0.,0.,None,np.zeros(n)
        idx = hard = g['index']
        flags = g['flags']
        certain = idx is not None and flags==['clean']
        margin = abs(g['margin'] or 0)
        marked = cyclic([v['marked'] for v in raw['values']]).mean(0)
        fallback = prior['predictions']['R-Marked'][0] if 'predictions' in prior else raw['fallback']
    if kind=='remove':
        idx = hard = top = None
        best = gap = margin = 0.
        certain = False
        soft = np.zeros(n)
        marked, fallback, flags = p,raw_idx,['unavailable']
    elif kind!='clean' and applied:
        name = dual['proposals'][arm]
        idx = hard = opts.index(name) if name in opts else None
        certain = certain and idx is not None
        if kind=='flip' and track=='local':
            opposite = {'left':'right','right':'left'}
            swapped = [' '.join([opposite[o.split()[0]],*o.split()[1:]]) for o in opts]
            soft = soft[[opts.index(o) for o in swapped]]
            top = idx
        if kind=='wrong_box':
            marked = cyclic(wrong['values']).mean(0) if track=='hybrid' and wrong and wrong['values'] else p
            fallback = raw_idx
            if marked is not p:
                raw_view = gate.aligned_probabilities(rows)
                wrong_view = gate.rotations(wrong['values'])
                fallback = gate.predict_one(historical_policy(seed),raw_view,lambda:wrong_view,raw_idx).pred
            if track=='local':
                top,soft = idx,np.eye(n)[idx] if idx is not None else np.zeros(n)
            elif wrong:
                certain,margin,flags = False,0.,['low_margin']
    hard = fallback if hard is None else hard
    if kind=='clean' and 'predictions' in prior:
        expected = local['predictions'] if track=='local' else prior['predictions']['FrameGuard-R1']
        if expected!=[hard]*n or prior['predictions']['SFT-Cyclic']!=[raw_idx]*n:
            raise ValueError('Historical clean baseline mismatch')
    dual_idx = winner(d,opts)
    locked = certain and idx in (raw_idx,dual_idx)
    # On confident conflicts only simultaneous visual opposition can displace geometry.
    veto = idx is not None and raw_idx==dual_idx and min(p[raw_idx]-p[idx],d[raw_idx]-d[idx])>=.05
    mask = np.ones(n,bool)
    if certain:
        mask[:] = False
        mask[idx] = True
        if veto:
            mask[raw_idx] = True
    context = [best/5,gap/5,min(margin,5),float(certain),float(idx is None),
               *[f in flags for f in ('low_margin','unavailable','multi_limb_overlap','owner_ambiguous','centerline_ambiguous')]]
    x = [[p[i],marked[i],d[i],soft[i],float(top==i),float(idx==i),*context] for i in range(n)]
    # Canonical semantic order resolves all ties independently of displayed option slots.
    order = sorted(range(n),key=opts.__getitem__)
    padded = np.zeros((4,len(x[0])))
    padded[:n] = np.asarray(x)[order]
    valid = np.zeros(4,bool)
    valid[:n] = mask[order]
    return dict(pre=pre_features(rows,opts,it['question']),post=padded,mask=valid,n=n,
                raw=order.index(raw_idx),hard=order.index(hard),geo=-1 if idx is None else order.index(idx),
                pure=order.index(winner(cyclic(z).mean(0),opts)),order=order,guard=locked,
                fallback=idx is None,legacy=[(int(np.argmax(v))+s)%n for s,v in enumerate(z)],
                clean=kind=='clean',applied=applied,id=it['id'],group=dual['group'])


class Policy(nn.Module):
    def __init__(self, pre, post):
        super().__init__()
        self.route = nn.Sequential(nn.Linear(pre,16),nn.Tanh(),nn.Linear(16,1))
        self.answer = nn.Sequential(nn.Linear(post,24),nn.Tanh(),nn.Linear(24,1))

    def forward(self,pre,post,mask):
        return self.route(pre).flatten(), self.answer(post).squeeze(-1).masked_fill(~mask,-1e4)


def tensors(records):
    return {k:torch.as_tensor(np.asarray([r[k] for r in records]),dtype=dtype)
            for dtype,keys in [(torch.float32,('pre','post')),(torch.bool,('mask','clean')),
                               (torch.long,('raw','hard','geo','n'))] for k in keys}


def loss_for(method,route,answer,data,y,cost):
    p = answer.softmax(-1)
    c = route.sigmoid()
    hit = p.gather(1,y[:,None]).flatten()
    skip = (data['raw']==y).float()
    if method=='CE':
        # Impossible targets behind the fixed guard have zero answer gradient.
        possible = data['mask'].gather(1,y[:,None]).flatten()
        target = ((answer.detach().argmax(1)==y).float()-skip>cost).float()
        return (F.cross_entropy(answer,y,reduction='none')*possible).mean()+F.binary_cross_entropy_with_logits(route,target)
    valid = torch.arange(4)[None,:]<data['n'][:,None]
    ref = .1*valid/data['n'][:,None]+.9*F.one_hot(data['hard'],4)
    kl = (p*(answer.log_softmax(-1)-ref.clamp_min(1e-20).log())).sum(1)
    route_kl = c*(F.logsigmoid(route)-np.log(.9))+(1-c)*(F.logsigmoid(-route)-np.log(.1))
    penalty = (data['clean'] & (data['geo']==y))*(1-hit)
    return (-(1-c)*skip-c*(hit-cost-.5*penalty)+.05*(route_kl+c*kl)).mean()


def fit(data,y,indices,seed,method,cost):
    torch.manual_seed(seed)
    model = Policy(data['pre'].shape[-1],data['post'].shape[-1])
    opt = torch.optim.Adam(model.parameters(),lr=.006)
    rng = np.random.default_rng(seed)
    for _ in range(10):
        order = rng.permutation(indices)
        for i in range(0,len(order),128):
            ix = order[i:i+128]
            batch = {k:v[ix] for k,v in data.items()}
            route,answer = model(batch['pre'],batch['post'],batch['mask'])
            opt.zero_grad()
            loss_for(method,route,answer,batch,y[ix],cost).backward()
            opt.step()
    return model


@torch.no_grad()
def infer(model,data):
    route,answer = model(data['pre'],data['post'],data['mask'])
    return route.sigmoid().numpy(),answer.argmax(1).numpy()


def choose_points(oof,raw,y):
    points = []
    for cost,(prob,post) in oof.items():
        for cut in np.unique(np.r_[0.,prob,1.]):
            call = prob>=cut
            points.append(dict(cost=cost,cut=float(cut),calls=int(call.sum()),
                               hits=int((np.where(call,post,raw)==y).sum())))
    high = max((p for p in points if p['cost']==0),key=lambda p:(p['hits'],-p['calls']))
    balanced = min((p for p in points if p['hits']>=high['hits']-.01*len(y)),
                   key=lambda p:(p['calls'],-p['hits']))
    return high,balanced,points


def train(run,seed,track,rows,folds,gold):
    clean = [features(row,track,'clean',seed) for row in rows]
    rng = np.random.default_rng(seed)
    faults = []
    for i in rng.permutation(len(clean)):
        kinds = ('flip','wrong_box') if len(faults)%2==0 else ('wrong_box','flip')
        kind = kinds[0]
        if rows[i][2]['applied'][track+'/'+kind]:
            faults.append(features(rows[i],track,kind,seed))
        if len(faults)==len(clean)//4:
            break
    if len(faults)!=len(clean)//4:
        raise ValueError('Fault quota not met')
    records = clean+faults
    data = tensors(records)
    y = torch.tensor([r['order'].index(gold[r['id']]) for r in records])
    fold = np.array([folds[r['id']] for r in records])
    clean_data = tensors(clean)
    models,picks,receipt = {},{},{}
    for method in ('RL','CE'):
        oof = {}
        for cost in (0.,.05,.15):
            prob,post = np.empty(len(clean)),np.empty(len(clean),int)
            for f in range(5):
                ix = np.flatnonzero(fold[:len(clean)]==f)
                net = fit(data,y,np.flatnonzero(fold!=f),seed,method,cost)
                prob[ix],post[ix] = infer(net,{k:v[ix] for k,v in clean_data.items()})
            oof[cost] = prob,post
        high,bal,points = choose_points(oof,clean_data['raw'].numpy(),y[:len(clean)].numpy())
        picks[method+'-High'],picks[method+'-Balanced'] = high,bal
        if method=='CE':
            picks['CE-Budget-Aligned'] = min(points,key=lambda p:(abs(p['calls']-picks['RL-Balanced']['calls']),-p['hits']))
        receipt[method] = {str(k):dict(prob=v[0].tolist(),post=v[1].tolist()) for k,v in oof.items()}
        for cost in oof:
            net = fit(data,y,np.arange(len(records)),seed,method,cost)
            models[method,cost] = net
            torch.save(net.state_dict(),run/f'{track}_{seed}_{method}_{cost}.pt')
    write(run/f'oof_{track}_{seed}.json',dict(ids=[r['id'] for r in clean],fold=fold.tolist(),
          faults=[r['id'] for r in faults],picks=picks,outputs=receipt))
    return models,picks


def predict_file(path,records,models,picks,track,split,kind,seed):
    data = tensors(records)
    preds = {'SFT-Cyclic':data['raw'].numpy(),'Hard-Rule':data['hard'].numpy(),
             'R3-Pooled-Cyclic':np.array([r['pure'] for r in records])}
    calls = {name:np.full(len(records),name!='SFT-Cyclic',bool) for name in preds}
    for name,point in picks.items():
        prob,post = infer(models[name.split('-')[0],point['cost']],data)
        calls[name] = prob>=point['cut']
        preds[name] = np.where(calls[name],post,preds['SFT-Cyclic'])
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as out:
        for i,r in enumerate(records):
            n = r['n']
            answers = {m:[r['order'][int(preds[m][i])]]*n for m in METHODS}
            out.write(json.dumps(dict(id=r['id'],group=r['group'],n=n,track=track,split=split,
                seed=seed,condition=kind,guard=r['guard'],geo=(r['order'][r['geo']] if r['geo']>=0 else None),
                fallback=r['fallback'],applied=r['applied'],legacy=r['legacy'],predictions=answers,
                calls={m:bool(calls[m][i]) for m in METHODS}),separators=(',',':'))+'\n')


def execute(run):
    import subprocess
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    foldpath = ROOT/'reports/v2_r0_readiness/train_5fold.json'
    folds = {r['id']:r['fold'] for r in read(checked(foldpath,read(foldpath.parent/'seal.json')[foldpath.name]))}
    labelpath = ROOT/'data/annotations/native_final_review_v2/train_gold.jsonl'
    gold = {r['id']:'ABCD'.index(r['answer']) for r in lines(checked(labelpath,read(labelpath.parent/'manifest.json')['outputs'][labelpath.name]))}
    if len(gold)!=2247 or set(folds)!=set(gold):
        raise ValueError('Invalid train supervision')
    write(run/'protocol.json',dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          script_sha256=digest(Path(__file__)),run=str(run.resolve()),seeds=SEEDS,methods=METHODS,
          source_seals=dict(R3=R3_HASH,R2=R2_HASH,R1=digest(ROOT/'reports/v2_r1_dual_frame/seal.json')),
          prepare_sha256=digest(run/'prepare.json'),folds_sha256=digest(foldpath),train_gold_sha256=digest(labelpath),
          frozen_vlm=True,device='cpu',torch=str(torch.__version__),api_calls=0,temperature=2.5,
          pure_r3_temperature=1,beta=.05,veto_error_cost=.5,route_costs=[0,.05,.15],
          joint_reference='P(call)=.9; hard baseline with 10% uniform smoothing',
          epochs=10,batch_size=128,optimizer='Adam lr=.006',faults='561 additional eligible views alternating flip/wrong',
          selection='train-only OOF; high: max hits at zero cost; balanced: min calls within 1 pp; CE budget nearest RL-balanced calls',
          missing_wrong_mark='use raw when no matched physical wrong-box marked readout exists',
          bootstrap=dict(draws=2000,seed=20260920,unit='source_group'),methods_cpu_cost='simulated routed calls from cached observations'))
    seals = {}
    for seed in SEEDS:
        banks = {s:axes(run,seed,s) for s in COUNTS}
        for track in TRACKS:
            models,picks = train(run,seed,track,banks['train'],folds,gold)
            for split in ('dev','test'):
                for kind in CONDITIONS if split=='dev' else ('clean',):
                    records = [features(r,track,kind,seed) for r in banks[split]]
                    name = f'blind/{track}/{seed}/{split}_{kind}.jsonl'
                    predict_file(run/name,records,models,picks,track,split,kind,seed)
                    seals[name] = digest(run/name)
            print(seed,track,'blind files written',flush=True)
    write(run/'blind/seal.json',dict(files=seals,protocol=digest(run/'protocol.json'),
          fits={p.name:digest(p) for pattern in ('oof_*.json','*.pt') for p in run.glob(pattern)}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','blind'))
    cli.add_argument('run',type=Path)
    args = cli.parse_args()
    (prepare if args.action=='prepare' else execute)(args.run)
