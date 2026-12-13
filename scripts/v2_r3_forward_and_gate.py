"""Collect physical cyclic R3 logits and validate blind coverage before grading.

Called by the GPU pipeline. CLI: seal RUN or grade RUN. Evaluation public
features are opened only after all train adapters have passed the training audit.
"""
import json
import math
import sys
from pathlib import Path

from PIL import Image

from v2_r3_build_data import (ROOT, SEEDS, checked, digest, evidence, local_view,
                              normal_box, public_r2, read, semantic, write)

COUNTS = dict(train=2247,dev=556,test=1107)
R1 = ROOT/'artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91'
PUBLIC = ROOT.parent/'native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91'


def eval_bank(split):
    if split not in ('dev','test'):
        raise ValueError(split)
    asset = read(ROOT/'reports/paper_p4_scale_9b/audit.json')['public_assets'][split]
    items = read(checked(PUBLIC/(split+'.json'),asset['public']))
    poses = {r['id']:r for r in read(checked(Path(asset['geometry_file']),asset['geometry_sha256']))}
    name = f'geometry/{split}.json'
    geometry = read(checked(R1/name,read(ROOT/'reports/v2_r1_dual_frame/seal.json')['files'][name]))
    observations,cuts = public_r2(split)
    changes = {}
    if split=='dev':
        p6 = Path(read(ROOT/'reports/paper_p6_mechanisms/audit.json')['source_run'])/'intervene'
        changes = {c['id']:c for c in read(checked(p6/'inputs.json',read(p6/'input_seal.json')['rows']))}
    records = []
    for it,g,obs in zip(items,geometry,observations,strict=True):
        key = it['id']
        if g['id']!=key or poses[key]['image_sha256']!=it['image_sha256']:
            raise ValueError('Unbound geometry')
        row = {k:it[k] for k in ('id','image','image_sha256','question')}
        row.update(group=it['source_group'],options=list(map(semantic,it['options'])),frame=g['frame'])
        with Image.open(checked(Path(it['image']),it['image_sha256'])) as im:
            size = im.size
        row['local'],row['candidates'] = local_view(row,obs,cuts['final'],size)
        source = read(checked(Path(it['tool_record']),it['tool_record_sha256']))
        if source['id']!=key:
            raise ValueError('Unbound tool receipt')
        fields = ((source['observation'].get('tool') or {}).get('observations') or {})
        box = normal_box(poses[key].get('target_box'),(1000,1000)) or normal_box(fields.get('target_box'),size)
        if box is None:
            normalized = Path(it['tool_record']).parents[1]/'items'/key/'normalized_geometry.json'
            if normalized.exists():
                value = read(normalized).get('value') or {}
                if value.get('status')=='ok':
                    box = normal_box(value.get('target_box'),(1000,1000))
        proposed = row['options'][g['index']] if g['index'] is not None else None
        view = evidence('hybrid',proposed,box,g['margin'],g['flags'])
        row['hybrid'] = {str(s):view for s in SEEDS}
        if split=='dev':
            change = changes[key]
            row['p6_wrong'] = None
            if change['changed']:
                wrong = normal_box(change['box'],size if change['units']=='pixels' else (1000,1000))
                vote = change['side'] if change['match'] is None else row['options'][change['match']]
                row['p6_wrong'] = evidence('hybrid',vote,wrong,0,['low_margin'])
        records.append(row)
    return records


def arms(split):
    conditions = ['clean','flip','wrong_box'] if split!='test' else ['clean']
    if split=='dev':
        conditions.append('remove')
    return ['direct',*[m+'/'+k for m in ('local','hybrid') for k in conditions]]


def collect(run,model,proc,seed,train):
    import torch
    from v2_r3_train import encode,get_view,messages
    for split in COUNTS:
        rows = list(train.values()) if split=='train' else eval_bank(split)
        folder = run/'blind'/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode(),(folder/(split+'.jsonl')).open('x',buffering=1) as stream:
            for row in rows:
                scores,applied,proposals = {},{},{}
                for arm in arms(split):
                    mode,kind = arm.split('/') if '/' in arm else (None,'direct')
                    view = get_view(row,mode,seed,kind)
                    if split=='dev' and arm=='hybrid/wrong_box':
                        view = row['p6_wrong']
                    applied[arm] = view is not None
                    if kind in ('flip','wrong_box') and view is None:
                        scores[arm] = scores[mode+'/clean']
                        proposals[arm] = proposals[mode+'/clean']
                        continue
                    proposals[arm] = view['proposed'] if view else 'none'
                    if kind=='remove':
                        scores[arm] = scores['direct']
                        continue
                    n = len(row['options'])
                    batch = encode(proc,messages(row,view,range(n)),model.device)
                    z = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,32:32+n].float()
                    scores[arm] = z.tolist()
                stream.write(json.dumps(dict(id=row['id'],group=row['group'],options=row['options'],
                    scores=scores,applied=applied,proposals=proposals),allow_nan=False)+'\n')


def inventory(run):
    files = {k:digest(run/k) for k in ('corpus_seal.json','training_audit.json','gpu.json','protocol.json')}
    for seed in SEEDS:
        for split,n in COUNTS.items():
            p = run/'blind'/str(seed)/(split+'.jsonl')
            source = run/'train_public.json' if split=='train' else PUBLIC/(split+'.json')
            axis = read(source)
            if len(axis)!=n or len({r['id'] for r in axis})!=n:
                raise ValueError('Blind denominator')
            with p.open() as stream:
                for it,r in zip(axis,map(json.loads,stream),strict=True):
                    k = len(it['options'])
                    if it['id']!=r['id'] or set(r['scores'])!=set(arms(split)):
                        raise ValueError('Blind identity')
                    for z in r['scores'].values():
                        if len(z)!=k or any(len(x)!=k or not all(map(math.isfinite,x)) for x in z):
                            raise ValueError('Incomplete cyclic logits')
            files[str(p.relative_to(run))] = digest(p)
    return files


def seal(run):
    write(run/'blind/seal.json',inventory(run))


def predictions(logits):
    n = len(logits)
    return [(max(range(n),key=row.__getitem__)+i)%n for i,row in enumerate(logits)]


def threshold(samples):
    # Small preregistered grid; ties prefer fewer calls and then the lower cutoff.
    def result(cut):
        pool = [r for r in samples if r['margin']<=cut]
        return sum(r['gain'] for r in pool), -len(pool), -cut
    return max((-1,0,.5,1,2,4,1e6),key=result)


def compare(records):
    import numpy as np
    result = {}
    groups,idx = np.unique([r[0] for r in records],return_inverse=True)
    counts = np.bincount(idx)
    for name in ('Vanilla','Circular'):
        def hit(values,y):
            return values[0]==y if name=='Vanilla' else all(v==y for v in values)
        a = np.array([int(hit(r[2],r[1])) for r in records])
        b = np.array([int(hit(r[3],r[1])) for r in records])
        delta = a-b
        grouped = np.bincount(idx,weights=delta)
        rng = np.random.default_rng(20260920)
        draws = rng.integers(len(groups),size=(2000,len(groups)))
        ci = np.quantile(grouped[draws].sum(1)/counts[draws].sum(1),[.025,.975])
        result[name] = dict(n=len(a),hits=int(a.sum()),reference_hits=int(b.sum()),
            wrong_to_right=int((delta>0).sum()),right_to_wrong=int((delta<0).sum()),
            net=int(delta.sum()),delta_ci95=ci.tolist())
    return result


def grade(run):
    from v2_r3_build_data import R2
    sealfile = run/'blind/seal.json'
    if read(sealfile)!=inventory(run):
        raise ValueError('Blind seal mismatch before grading')
    def labels(folder,name):
        p = ROOT/'data/annotations'/folder/name
        return {r['id']:'ABCD'.index(r['answer']) for r in map(json.loads,
                checked(p,read(p.parent/'manifest.json')['outputs'][name]).read_bytes().splitlines())}
    train_y = labels('native_final_review_v2','train_gold.jsonl')
    dev_y = labels('native_official_v3','val_gold.jsonl')
    bank = {r['id']:r for r in read(run/'train_public.json')}
    p2 = read(ROOT/'reports/paper_p2_dual_stream/audit.json')
    p6 = Path(read(ROOT/'reports/paper_p6_mechanisms/audit.json')['source_run'])/'intervene/blind'
    metrics,policies = {},{}
    paired = {}
    for seed in map(str,SEEDS):
        priorname = f'prior_{seed}.json'
        priors = {r['id']:r['init'] for r in read(checked(Path(p2['run'])/priorname,p2['public_inputs'][priorname]))}
        p6rows = {r['id']:r for r in read(checked(p6/(seed+'.json'),read(p6/'seal.json')[seed]))}
        r2name = f'blind/4B/{seed}/dev/rows.jsonl'
        r2rows = {r['id']:r for r in map(json.loads,checked(R2/r2name,
            read(ROOT/'reports/v2_r2_local_stack/seal.json')[r2name]).read_bytes().splitlines())}
        records = {}
        def add(name,row,y,a,b):
            records.setdefault(name,[]).append((row['group'],y,a,b))
        for split,yaxis in [('train',train_y),('dev',dev_y)]:
            raw = list(map(json.loads,(run/'blind'/seed/(split+'.jsonl')).read_bytes().splitlines()))
            if {r['id'] for r in raw}!=set(yaxis):
                raise ValueError('Label identity mismatch')
            for mode in ('local','hybrid'):
                samples = []
                for r in raw:
                    key = r['id']
                    y = yaxis[key]
                    preds = {k:predictions(z) for k,z in r['scores'].items()}
                    direct,clean = preds['direct'],preds[mode+'/clean']
                    if split=='train':
                        hard = bank[key]['family']=='animal4' or (bank[key]['called_fallback'][seed]
                            if mode=='hybrid' else bank[key]['local']['proposed']=='none')
                        z = sorted(r['scores']['direct'][0],reverse=True)
                        samples.append(dict(id=key,fold=bank[key]['fold'],hard=hard,
                            margin=z[0]-z[1],gain=int(all(v==y for v in clean))-int(all(v==y for v in direct)),
                            row=r,direct=direct,clean=clean))
                    else:
                        ref = r2rows[key]['predictions'] if mode=='local' else p6rows[key]['predictions']['clean']['agent']
                        add(f'dev/{mode}/clean',r,y,clean,ref)
                        remove_ref = p6rows[key]['predictions']['remove']['agent']
                        add(f'dev/{mode}/remove',r,y,preds[mode+'/remove'],remove_ref)
                    for kind in ('flip','wrong_box'):
                        arm = mode+'/'+kind
                        proposal = r['proposals'][arm]
                        hardpred = [r['options'].index(proposal)]*len(direct) if proposal!='none' else direct
                        if split=='dev' and mode=='hybrid':
                            hardpred = p6rows[key]['predictions']['wrong' if kind=='wrong_box' else kind]['agent']
                        add(f'{split}/{arm}',r,y,preds[arm],hardpred)
                        if r['applied'][arm]:
                            add(f'{split}/{arm}/exposed',r,y,preds[arm],hardpred)
                if split=='train':
                    for fold in range(5):
                        fit = [v for v in samples if v['hard'] and v['fold']!=fold]
                        cut = threshold(fit)
                        policies[f'{seed}/{mode}/{fold}'] = cut
                        for v in samples:
                            if not v['hard'] or v['fold']!=fold:
                                continue
                            pred = v['clean'] if v['margin']<=cut else v['direct']
                            add(f'train/{mode}/hard_oof_vs_init',v['row'],yaxis[v['id']],pred,priors[v['id']])
                            add(f'train/{mode}/hard_oof_vs_direct',v['row'],yaxis[v['id']],pred,v['direct'])
        metrics[seed] = {k:compare(v) for k,v in records.items()}
        for k,v in records.items():
            paired.setdefault(k,[]).extend(v)
    metrics['three_seed_pooled'] = {k:compare(v) for k,v in paired.items()}
    overall = metrics['three_seed_pooled']
    passed = all(overall[f'train/{mode}/hard_oof_vs_init']['Circular']['net']>0 and
        all(overall[f'train/{mode}/{k}']['Circular']['delta_ci95'][0]>0 for k in ('flip','wrong_box'))
        for mode in ('local','hybrid'))
    write(run/'metrics.json',dict(blind_sha256=digest(sealfile),scores=metrics,gate_cutoffs=policies,
        decision='Go' if passed else 'No-Go',old_p2_net_questions=-3.67,
        scope='Only the gate is cross-fitted. Train probes use SFT-exposed images.'))


if __name__=='__main__':
    action,folder = sys.argv[1:]
    run = Path(folder)
    if action=='seal':
        seal(run)
    elif action=='grade':
        grade(run)
    else:
        raise ValueError(action)
