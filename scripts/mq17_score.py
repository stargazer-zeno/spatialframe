"""Reproduce MQ17 aggregates from sealed training diagnostics.

Usage: python -B scripts/mq17_score.py RUN MQ8 MQ9 MQ16 MQ10 NEW.json.
Both models must finish before loading the original scoring labels.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from mq8_data import digest, checked, dump
from mq8_read import read_scores
from mq16_features import REVISIONS, TOKENS, MODES, PIXELS, prompt
from mq16_fit import verify, load
from mq16_order import train_views
from mq16_score import pairs, arm
from mq17_data import SEED, check, design, separate, PROMPTS, SUFFIX
from mq17_stats import DRAWS, colors, mirror, views

HERE = Path(__file__).parent


def archive(run, model, rows):
    folder = run/model
    seal = load(folder/'seal.json')
    expected = {'config.json','scores.npy','states.npy','keys.jsonl'}
    check(set(seal['files'])==expected and seal['n']==6640 and seal['visual']>0, 'incomplete archive')
    for name, sha in seal['files'].items():
        check(digest(folder/name)==sha, 'changed '+name)
    cfg = load(folder/'config.json')
    depth, width = (36,4096) if model=='Qwen3-VL-8B-Instruct' else (32,2560)
    requirements = dict(model=model,revision=REVISIONS[model],seed=SEED,labels=list(TOKENS),
                        jobs=digest(run/'plan/items.jsonl'), code=digest(HERE/'mq17_infer.py'),
                        batch=[10,8],depths=[3*depth//4,depth],pixels=PIXELS,
                        attention='sdpa',dtype='bfloat16')
    check(all(cfg[k]==v for k,v in requirements.items()), 'config mismatch')
    keys = checked(folder,'keys.jsonl','seal.json')
    expected_keys = [[i,name,j] for i,r in enumerate(rows)
                     for name in ['original',*sorted(r['masks'])] for j in (0,1)]
    check(keys==expected_keys and len(keys)==6640,'row alignment')
    z = np.load(folder/'scores.npy', allow_pickle=False)
    h = np.load(folder/'states.npy', mmap_mode='r', allow_pickle=False)
    check(z.dtype==np.float32 and z.shape==(6640,6) and np.isfinite(z).all(), 'scores')
    check(h.dtype==np.float16 and h.shape==(6640,2,width) and np.isfinite(h).all(), 'features')
    return keys,z.astype(float),h,dict(files=seal,config={k:v for k,v in cfg.items()
                                                        if k not in ('host','pid')})


def join_mirror(m, assist, rows, originals, index, y):
    src = checked(m,'public.jsonl','inputs.seal.json')
    pos = checked(m,'regions.jsonl','pose.seal.json')
    t = checked(m,'teacher.jsonl','pose.seal.json')
    slots = {r['sha']:i for i,r in enumerate(src)}
    by_sha = {r['sha']:i for i,r in enumerate(originals)}
    check(len(slots)==len(src)==264 and len(by_sha)==len(originals)==1072, 'duplicates')
    full = np.array([by_sha[r['sha']] for r in rows])
    old = np.array([slots[r['sha']] for r in rows])
    target = {}
    labels = {r['id']:r for r in checked(assist/'sample','labels.jsonl','seal.json')}
    for r in checked(assist/'sample','public.jsonl','seal.json'):
        lab = labels[r['id']]
        if lab['source']=='mirror':
            check(lab['pair']==r['sha'] and r['sha'] not in target and lab['target'] in (0,1)
                  and pos[slots[r['sha']]]['points']==r['points'], 'assisted alignment')
            target[r['sha']] = lab['target']
    known = np.array([target.get(r['sha'],-1) for r in rows])
    check(len(target)==(known>=0).sum()==10, 'assisted subset')
    for r,i,j in zip(rows,full,old):
        check(index[i]['id']==src[j]['id']==pos[j]['id']==t[j]['id'] and
              index[i]['group']==src[j]['group'] and index[i]['part']=='hand' and
              r['points']==pos[j]['points'] and r['image']==src[j]['image'] and
              r['text']==[prompt(originals[i],k) for k in ('native','swap')], 'MQ alignment')
        masks = design(pos[j]['points'],t[j]['size'],r['sha'],t[j]['joints'])[0]
        check(r['masks']=={k:list(v) for k,v in masks.items()}, 'mask drift')
    arm_ok = np.array(['arm0' in r['masks'] for r in rows])
    separate_ok = np.array(['arm0' in r['masks'] and all(
        separate(r['masks']['hand'+i],r['masks']['arm'+j]) for i in '01' for j in '01')
        for r in rows])
    check(len(rows)==184 and arm_ok.sum()==125 and separate_ok.sum()==65, 'mask coverage')
    teacher_left = np.array([t[j]['left_index'] for j in old])
    check(np.isin(teacher_left,[0,1]).all(), 'invalid teacher')
    proxy = teacher_left ^ (y[full]>0)
    groups = np.array([originals[i]['question'] for i in full])
    return full,old,(y[full],groups,proxy,known,arm_ok,separate_ok)


def join_views(v, group, rows):
    folder=v/group
    photos=checked(folder,'public.jsonl','inputs.seal.json')
    centers=checked(folder,'regions.jsonl','pose.seal.json')
    meta=checked(folder,'sides.jsonl','labels.seal.json')
    check(len(meta)==len(photos)==len(centers)==len(rows),'view count')
    for r,p,c,t in zip(rows,photos,centers,meta):
        masks=design(c['points'],(1280,720),p['sha'])[0]
        check(p['id']==t['id']==c['id'] and r['sha']==p['sha'] and r['points']==c['points']
              and r['text']==[PROMPTS['body']+SUFFIX]*2 and r['image']==p['image']
              and r['masks']=={k:list(v) for k,v in masks.items()}, 'view identity')
    return meta


def replay(model,a,originals,y,folds,source):
    """Fit on the old unperturbed folds only and verify against public counts."""
    a0,b0 = [source[MODES.index(mode),:,-1].astype(float) for mode in ('native','swap')]
    heads = []
    predicted=np.empty((len(folds),2))
    for fold in range(4):
        use=folds!=fold
        w,bias=train_views(a0[use],b0[use],y[use])
        heads.append((w,bias))
        for k,features in enumerate((a0,b0)):
            predicted[~use,k]=features[~use]@w+bias
    public=load(Path('reports/mq16_body/order.json'))
    check(public==load(a/'order.json'), 'changed reference')
    prior=public['models'][model]['arms']['both']
    match=pairs(originals,y)
    for j,key in enumerate(('original','swapped')):
        check(arm(np.sign(predicted[:,j]),y,match)==prior[key], 'previous split')
    check(((predicted*y[:,None])>0).all(1).sum()==prior['both_orders'],'previous accuracy')
    return heads,predicted


def unpack(keys,z,h,nrows,heads,folds):
    """Keys are row, occluded position, then prompt. No cross-row inference."""
    n=len(folds)
    primary=[{} for _ in range(n)]
    direct=[{} for _ in range(n)]
    others=[{} for _ in range(nrows-n)]
    for k in range(0,len(keys),2):
        i,mask,_=keys[k]
        s=z[k:k+2]
        if i<n:
            w,bias=heads[folds[i]]
            primary[i][mask]=h[k:k+2,-1].astype(float)@w+bias
            direct[i][mask]=(s[:,1]-s[:,0])*[1,-1]
        else:
            others[i-n][mask]=np.logaddexp(s[:,4],s[:,5])-np.logaddexp(s[:,2],s[:,3])
    return primary,direct,others


def score(run,m,v,a,assist):
    plan=run/'plan'
    manifest=load(plan/'seal.json')
    rows=checked(plan,'items.jsonl','seal.json')
    check(manifest['code']==digest(HERE/'mq17_data.py') and manifest['seed']==SEED and
          [r['group'] for r in rows]==['mirror']*184+['fixed']*76+['pilot']*304,'plan')
    archives={model:archive(run,model,rows) for model in REVISIONS}
    originals,index,y,folds,sources,_=verify(a)
    full,old,args=join_mirror(m,assist,rows[:184],originals,index,y)
    fixed=join_views(v,'fixed',rows[184:260])
    pilot=join_views(v,'pilot',rows[260:])
    out={}
    for model,(keys,z,h,meta) in archives.items():
        heads,prior=replay(model,a,originals,y,folds,sources[model][0])
        new,direct,views_all=unpack(keys,z,h,len(rows),heads,folds[full])
        b=np.array([r['original'] for r in new])
        ref=prior[full]
        replay_stats=dict(changed=int((np.sign(b)!=np.sign(ref)).sum()),
            previous_both=int((ref*args[0][:,None]>0).all(1).sum()),
            max_abs=float(np.abs(b-ref).max()))
        original=mirror(new,*args)
        raw=mirror(direct,*args)
        fixed_summary=views(views_all[:76],fixed,True)
        synced=views(views_all[76:],pilot,False)
        color_dir=m/('q8' if model=='Qwen3-VL-8B-Instruct' else 'q4')
        check(load(color_dir/'config.json')['revision']==REVISIONS[model],'MQ8 model')
        _,use,_,_,markers=read_scores(m,color_dir)
        check(use[old].all(),'marker availability')
        marker=colors(markers[old],args[0],args[1])
        gate=bool(original['arm']['arm']['signed']['ci'][0]>0 and
                  original['separate']['arm']['signed']['mean']>0 and
                  fixed_summary['effects']['signed']['ci'][0]>0)
        out[model]=dict(readout=original, letters=raw, old_vs_new=replay_stats,
                        fixed=fixed_summary, pilot=synced, markers=marker,
                        screen_pass=gate, archive=meta)
    return dict(seed=SEED,draws=DRAWS,models=out,gate=all(r['screen_pass'] for r in out.values()),
                plan=manifest,numpy=np.__version__,python=sys.version.split()[0],
                proxy_hits_on_assisted=int((args[2]==args[3]).sum()),
                code={p.name:digest(p) for p in sorted(HERE.glob('mq17_*.py'))})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('run','mq8','mq9','mq16','mq10','out'):
        parser.add_argument(field,type=Path)
    p=parser.parse_args()
    result=score(p.run,p.mq8,p.mq9,p.mq16,p.mq10)
    dump(p.out,result)
    print(p.out, 'training diagnostics', result['gate'])
    for model,r in result['models'].items():
        print(model,'arm',r['readout']['arm']['arm']['signed'],'fixed',r['fixed']['effects'])
