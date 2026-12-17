"""Score a complete S3 seal and independently replay its matrices, policy weights and CIs.

Usage: v3_s3_recount.py RUN. Only the verified MirrorQA dev-only label file and S2
training labels are opened. Detailed per-seed and pooled cells are written as JSON.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from mirrorframe.symguard_rl_v3 import Policy, route_question
from v3_s1_extract_and_baseline import checked,digest,save_new
from v3_s1_recount import file_hash
from v3_s2_build_corpus import Inputs
from v3_s3_symguard_rl import MODELS, POINTS, REPORT, ROOT, SEEDS, expert_inputs, inputs, kmaximum


def require_seal(run,report):
    seal=json.loads((report/'seal.json').read_bytes())
    if (seal.get('heldout_gold_opened') is not False or seal.get('dev_gold_opened') is not False
            or (seal.get('official'),seal.get('dev_extra'),seal.get('external_extra'))!=(9905,2224,2100)
            or Path(seal['run']).resolve()!=run.resolve()):
        raise ValueError('invalid blind seal')
    for model in MODELS:
        for seed in SEEDS:
            for name in ('blind.npz','oof.npz','selection.json'):
                if f'policies/{model}/{seed}/{name}' not in seal['files']:
                    raise ValueError('incomplete blind seal')
    for path,expected in seal['files'].items():
        if file_hash(run/path)!=expected:
            raise ValueError('S3 fingerprint mismatch '+path)
    return seal


def dev_labels():
    path=ROOT/'data/annotations/native_official_v3'
    manifest=json.loads((path/'manifest.json').read_bytes())
    return {digest(('MirrorQA|dev|'+r['id']).encode()):ord(r['answer'])-65
            for r in map(json.loads,checked(path/'val_gold.jsonl',manifest['outputs']['val_gold.jsonl']).splitlines())}


def replay(run,model,seed,split,bundle,archive,kmax):
    rows,raw,dual,geo,det=bundle
    from mirrorframe.symguard_rl_v3 import semantic_order
    for i,r in enumerate(rows):
        uid=r['id']
        n=len(r['options'])
        semantic=semantic_order(r['options'])
        # Sum probabilities in original slots. S2 columns are displayed letters.
        probabilities=np.asarray(raw[uid],dtype=float)
        original=probabilities.sum(axis=0)
        votes=[0.]*n
        for shift,letters in enumerate(dual[uid]['logits']):
            exp=[math.exp(float(v)-max(letters)) for v in letters]
            for j,value in enumerate(exp):
                votes[(shift+j)%n]+=value/sum(exp)
        counts={'Direct-Cyclic':int(max(semantic,key=original.__getitem__)),
                'S2-Dual-Stream':int(max(semantic,key=votes.__getitem__)),
                'UP-SymPL-Geo':r['proposal'],'Kinematic-2D-Geo':geo.get(uid,(None,))[0]}
        if det:
            counts['SymPL-Det']=det[uid]
        for method,value in counts.items():
            if archive[method][i,0]!=(-1 if value is None else value):
                raise ValueError(('baseline replay',uid,method))
    # Separate, one-question execution via callbacks. Full-mode recomputes the mask
    # even when the public short circuit already determines the only legal slot.
    folder=run/'policies'/model/str(seed)
    selections=json.loads((folder/'selection.json').read_bytes())
    decisions=0
    networks={}
    shape={k:np.empty((1,n)) for k,n in [('pre',22),('post1',17),('post2',25)]}
    for i,r in enumerate(rows):
        fold=r['fold'] if split=='train' else -1
        uid=r['id']
        for name in POINTS:
            _,tau,_,bias=selections[str(fold)]['points'][name]
            key=fold,name
            if key not in networks:
                weights=torch.load(folder/(str(fold)+'_'+name+'.pt'),weights_only=True)
                for field,layer in [('pre','route'),('post1','heads.0'),('post2','heads.1')]:
                    shape[field]=np.empty((1,weights[layer+'.0.weight'].shape[1]))
                net=Policy(shape).eval()
                net.load_state_dict(weights)
                networks[key]=net
            calls=[]
            def posterior():
                calls.append(uid)
                return dual[uid]['logits']
            def execute(early):
                return route_question(networks[key],r,raw[uid],kmax,tau,bias,
                                      lambda:geo.get(uid,(None,0.,('requires_3d',))),
                                      lambda:(r['proposal'],r['margin'],r['flags']),posterior,early)
            answer=execute(True)
            if len(calls)!=int(answer[1]==2 and not answer[2]) or tuple(archive[name][i])!=answer:
                raise ValueError(('lazy replay mismatch',model,seed,uid,name,answer,archive[name][i]))
            if name=='SymGuard-RL-Balanced':
                full=execute(False)
                assert answer[0]==full[0] and tuple(archive[name+'-NoEarlyExit'][i])==full
            decisions+=1
    return decisions


def grouped_ci(delta,groups,repeat):
    names,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(20260920)
    if repeat:
        # Independent accumulator with cluster multiplicities, integer hit totals.
        totals=defaultdict(lambda:[0,0])
        for value,group in zip(delta,groups):
            totals[group][0]+=int(value)
            totals[group][1]+=1
        den=np.array([totals[g][1] for g in names])
        num=np.array([totals[g][0] for g in names])
    else:
        den=np.bincount(inv)
        num=np.bincount(inv,weights=delta)
    draws=[]
    for _ in range(20):
        sampled=rng.integers(len(names),size=(100,len(names)))
        if repeat:
            # Offset each draw into a separate bincount row.
            counts=np.bincount((sampled+np.arange(100)[:,None]*len(names)).ravel(),
                               minlength=100*len(names)).reshape(100,-1)
            draws.extend((counts@num)/(counts@den))
        else:
            draws.extend(num[sampled].sum(1)/den[sampled].sum(1))
    return np.percentile(draws,[2.5,97.5])


def summarize(arrays,y,groups,repeat=False):
    result={}
    for name,matrix in arrays.items():
        # [seeds, questions, fields]; resample each source together across seeds.
        hit=matrix[:,:,0]==y
        a,e,c=matrix[:,:,1],matrix[:,:,2],matrix[:,:,3]
        base=arrays['Direct-Cyclic'][:,:,0]==y
        helped=int((hit & ~base).sum())
        harmed=int((~hit & base).sum())
        num=hit.shape[0]
        delta=hit.sum(0)-base.sum(0)
        ci=grouped_ci(delta,groups,repeat)/num
        result[name]=dict(n=len(y),seeds=num,correct=int(hit.sum()),accuracy=float(hit.mean()),
                          accuracy_per_seed=hit.mean(1).tolist(),actions=np.bincount(a.ravel(),minlength=3).tolist(),
                          early_exits=int(e.sum()),posterior_saved_per_tier2=float(e.sum()/max(1,(a==2).sum())),
                          saved_per_question=float(e.mean()),mean_cost=float(c.mean()/100),
                          helped=helped,harmed=harmed,net=helped-harmed,
                          delta_vs_direct=float(delta.mean()/num),ci_vs_direct=ci.tolist())
    for rl,ce in [('SymGuard-RL-High','CE-High'),('SymGuard-RL-Balanced','CE-Balanced'),
                  ('SymGuard-RL-Balanced','CE-Budget-Aligned')]:
        left=arrays[rl][:,:,0]==y
        right=arrays[ce][:,:,0]==y
        delta=left.sum(0)-right.sum(0)
        result[rl+' vs '+ce]=dict(delta=float(delta.mean()/len(left)),ci=(grouped_ci(delta,groups,repeat)/len(left)).tolist(),
                                   helped=int((left & ~right).sum()),harmed=int((right & ~left).sum()))
    return result


def recount_cells(arrays,truth,groups):
    """Reduce unpaired scalar decisions into independent integer numerators."""
    n=len(truth)
    cells={}
    hits={key:(a[:,:,0]==truth[None,:]).astype(np.int64) for key,a in arrays.items()}
    for name,a in arrays.items():
        flags=hits[name]
        differences=flags-hits['Direct-Cyclic']
        seeds=len(a)
        total=n*seeds
        flat=a.reshape(-1,4).tolist()
        actions=[sum(row[1]==tier for row in flat) for tier in range(3)]
        saved=sum(row[2] for row in flat)
        scores=[sum(map(int,seed)) for seed in flags]
        helped=np.count_nonzero(differences==1)
        harmed=np.count_nonzero(differences==-1)
        by_question=np.sum(differences,axis=0)
        cells[name]=dict(n=n,seeds=seeds,correct=sum(scores),accuracy=sum(scores)/total,
                         accuracy_per_seed=[v/n for v in scores],actions=actions,early_exits=saved,
                         posterior_saved_per_tier2=saved/max(actions[2],1),saved_per_question=saved/total,
                         mean_cost=sum(row[3] for row in flat)/(total*100),helped=helped,harmed=harmed,
                         net=helped-harmed,delta_vs_direct=(helped-harmed)/total,
                         ci_vs_direct=grouped_ci(by_question,groups,True)/seeds)
    for left,right in [('SymGuard-RL-High','CE-High'),('SymGuard-RL-Balanced','CE-Balanced'),
                       ('SymGuard-RL-Balanced','CE-Budget-Aligned')]:
        flip=hits[left]-hits[right]
        h=int(np.count_nonzero(flip==1))
        d=int(np.count_nonzero(flip==-1))
        cells[left+' vs '+right]=dict(delta=(h-d)/flip.size,helped=h,harmed=d,
            ci=grouped_ci(sum(flip),groups,True)/len(flip))
    return cells


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def write_report(report):
    """Render verified seed-pooled numerators into compact report tables."""
    def read(name):
        return json.loads((report/name).read_bytes())
    metrics=read('metrics.json')
    route=read('routing.json')
    seal=read('seal.json')
    run=Path(seal['run'])
    s=['','## 实测结果','',
       '表中准确率和调用比例均为三种子合并结果。准确率分母为每个条件的题数乘三。三次策略评测共享题目，配对区间按来源组重采样，每次同时保留该组的全部题目与种子。完整逐种子准确率、纠错与致错计数、动作计数、有效成本及配对区间见 [metrics.json](metrics.json)。全盲正式题的路由统计见 [routing.json](routing.json)。']
    methods=['Direct-Cyclic','Kinematic-2D-Geo','UP-SymPL-Geo','S2-Dual-Stream','CE-High','CE-Balanced','CE-Budget-Aligned','SymGuard-RL-High','SymGuard-RL-Balanced']
    def pct(v):
        return f'{v*100:.2f}'
    def difference(c):
        return f"{100*c['delta']:+.2f} [{100*c['ci'][0]:+.2f}, {100*c['ci'][1]:+.2f}]"
    for model,both in metrics.items():
        s+=['',f'### {model}','']
        for split in ('train','eval'):
            cells=both[split]
            keys=(['all','F_BODY','F_CAM','F_ALLO','F_XVIEW','clean','narrow_wedge','azimuth_flip','depth_swap','wrong_box']
                  if split=='train' else ['clean','remove','side_flip','azimuth_flip','wrong_box'])
            labels=methods.copy()
            if split=='eval':
                labels.insert(1,'SymPL-Det')
            s+=['五折 OOF，准确率 %。' if split=='train' else 'MirrorQA dev，准确率 %。','',
                '| 条件 | 题数 | '+' | '.join(labels)+' |','|---|---:|'+'---:|'*len(labels)]
            for key in keys:
                s+=['| '+key+' | '+str(cells[key][labels[0]]['n'])+' | '+' | '.join(pct(cells[key][m]['accuracy']) for m in labels)+' |']
            s+=['','| 条件 | High RL−CE [95% CI] pp | Balanced RL−同预算 CE [95% CI] pp | 纠错 / 致错¹ | Skip / 2D / 3D (%) | 节省后验 / 已选三维 | 有效成本 |',
                '|---|---:|---:|---:|---:|---:|---:|']
            for key in keys:
                cell=cells[key]
                rl=cell['SymGuard-RL-Balanced']
                totals=sum(rl['actions'])
                actions=' / '.join(pct(x/totals) for x in rl['actions'])
                s+=[f"| {key} | "+difference(cell['SymGuard-RL-High vs CE-High'])+' | '+
                    difference(cell['SymGuard-RL-Balanced vs CE-Budget-Aligned'])+
                    f" | {rl['helped']} / {rl['harmed']} | {actions} | {rl['early_exits']} / {rl['actions'][2]} | {rl['mean_cost']:.4f} |"]
            s+=['','¹ 相对同题 Direct-Cyclic，计数跨三种子求和。','']
        a=route[model]['SymGuard-RL-Balanced']
        s+=[f"正式盲题 9,905 × 3，Balanced 后验节省 {a['saved']}/{a['tier2']} 次三维调用（{pct(a['saved_rate'])}%），占全部路由决策 {pct(a['saved_per_question'])}%。逐题短路与完整输出差异 0。"]
        s+=['','| 策略种子 | RL-Balanced 清洁选点成本 | CE-Budget-Aligned 清洁选点成本 | 预算差 CE−RL |','|---|---:|---:|---:|']
        for folder in sorted((run/'policies'/model).iterdir()):
            choice=json.loads((folder/'selection.json').read_bytes())['-1']
            grid={tuple(r[:4]):r[-1] for r in choice['grid']}
            cost=[grid[tuple(choice['points'][m])] for m in ('SymGuard-RL-Balanced','CE-Budget-Aligned')]
            s+=[f'| {folder.name} | {cost[0]:.4f} | {cost[1]:.4f} | {cost[1]-cost[0]:+.4f} |']
    s+=['','## 盲三维干预','','| 条件 | 适用 / 300 | 建议改变 / 300 | 改变比例 |','|---|---:|---:|---:|']
    faults=json.loads((run/'blind/faults.json').read_bytes())
    for kind in dict.fromkeys(r['kind'] for r in faults):
        part=[r for r in faults if r['kind']==kind]
        changed=sum(r['proposal_changed'] for r in part)
        s+=[f"| {kind} | {sum(r['applicable'] for r in part)} | {changed} | {pct(changed/300)}% |"]
    s+=['','第三桶抽得 multi_object_facing 60、multi_object_same_direction 23、multi_object_parallel 17。上述改变仅衡量公开几何响应。六个保留测试基准的金标仍由 S4 开封。','']
    p=report/'README.md'
    p.write_text(p.read_text().split('\n## 实测结果')[0].rstrip()+'\n'+'\n'.join(s))


def score(run):
    seal=require_seal(run,REPORT)
    gold=dev_labels()
    inp=Inputs()
    dev={r['id']:r['source_group'] for r in inp.eval if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    assert set(gold)==set(dev) and len(dev)==556
    train_labels=inputs('labels')
    kmax=kmaximum()
    summary={}
    counts={}
    routing={}
    for model in MODELS:
        summary[model]={}
        for split,filename in [('train','oof.npz'),('eval','blind.npz')]:
            banks=defaultdict(list)
            for seed in SEEDS:
                deploy=seed if model==MODELS[0] else SEEDS[0]
                bundle=expert_inputs(run,model,split,deploy)
                rows=bundle[0]
                with np.load(run/'policies'/model/str(seed)/filename) as archive:
                    if split=='eval':
                        assert json.loads((run/'blind/order.json').read_bytes())==[r['id'] for r in rows]
                    counts[f'{model}/{seed}/{split}']=replay(run,model,seed,split,bundle,archive,kmax)
                    for key in archive.files:
                        banks[key].append(archive[key])
            banks={k:np.stack(v) for k,v in banks.items()}
            cells=defaultdict(list)
            for i,r in enumerate(rows):
                if split=='train':
                    keys=['all',r['frame'],r['kind'],r['frame']+'/'+r['kind']]
                else:
                    keys=[r['kind']] if r['parent'] in dev else []
                for key in keys:
                    cells[key].append(i)
            if split=='eval':
                official=np.array([r['kind']=='clean' for r in rows])
                assert official.sum()==9905
                routing[model]={}
                for method,matrix in banks.items():
                    a=matrix[:,official,1]
                    e=matrix[:,official,2]
                    routing[model][method]=dict(n=9905,seeds=len(SEEDS),tier2=int((a==2).sum()),
                            saved=int(e.sum()),saved_rate=float(e.sum()/max(1,(a==2).sum())),
                            saved_per_question=float(e.mean()),actions=np.bincount(a.ravel(),minlength=3).tolist(),
                            mean_cost=float(matrix[:,official,3].mean()/100))
            results={}
            for key,ix in cells.items():
                truth=np.array([train_labels[rows[i]['id']] if split=='train' else gold[rows[i]['parent']] for i in ix])
                groups=np.asarray([rows[i]['source_group'] if split=='train' else dev[rows[i]['parent']] for i in ix])
                sub={k:m[:,ix] for k,m in banks.items()}
                cell=summarize(sub,truth,groups)
                compare(cell,recount_cells(sub,truth,groups))
                results[key]=cell
            summary[model][split]=results
            print('replayed',model,split,flush=True)
    save_new(REPORT/'metrics.json',summary)
    save_new(REPORT/'routing.json',routing)
    save_new(REPORT/'independent_recount.json',dict(seal_sha256=file_hash(REPORT/'seal.json'),
             weights_and_raw_replay=counts,heldout_gold_opened=False,official=seal['official'],
             early_exit_differences=0,bootstrap_draws=2000,bootstrap_seed=20260920,tolerance=1e-12,
             metrics_sha256=file_hash(REPORT/'metrics.json'),routing_sha256=file_hash(REPORT/'routing.json')))

    write_report(REPORT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    score(parser.parse_args().run)
