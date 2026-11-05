"""Source-fold selection of conservative utility routes with frozen answers.

Usage: python -m mirrorframe.conservative_router prepare|fit|evaluate|live
[--output RUN]. Reuses immutable fit counterfactuals, writes versioned protocol,
CV predictions and exact ridge heads; held-source generation never reads gold.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from . import decoupled_router as parent
from .io import read_jsonl, write_json, write_jsonl, sha256
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .pipeline_v1 import available_gpu, load_policy, FORCED_PREFIX, OnlineTool
from .pipeline_training import named_hash
from .visual_training import claim_gpu
from .trajectory_dialogue import parse_action

ART = ROOT/'artifacts/conservative_router_v1'
SEED = 20261107
COLLECT = ROOT/'artifacts/runs/20261105T165950Z_pengxingchen-91_decoupled_router_v1/collect'


def ridge(x, y, columns, penalty):
    """Solve mean squared utility + penalty*sum(w^2); intercept unpenalized."""
    x = np.asarray(x, dtype=np.float64)[:, columns]
    mean = x.mean(0); std = np.maximum(x.std(0), 1e-6)
    z = np.clip((x-mean)/std, -8, 8)
    a = np.column_stack([z, np.ones(len(z))])
    reg = np.diag([penalty]*len(columns)+[0.])
    w = np.linalg.solve(a.T@a/len(a)+reg, a.T@np.asarray(y)/len(a))
    return dict(columns=columns, mean=mean.tolist(), std=std.tolist(), weight=w[:-1].tolist(), bias=float(w[-1]))


def predict(head, features):
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (39,) or not np.isfinite(x).all():
        raise ValueError('invalid public features')
    if head.get('no_call'):
        return dict(score=0., probability=0., call=False)
    z = np.clip((x[head['columns']]-head['mean'])/head['std'], -8, 8)
    score = float(z@head['weight']+head['bias'])
    margin = score-head['threshold']
    return dict(score=score, probability=float(1/(1+np.exp(-np.clip(margin/.1, -60, 60)))), call=margin>0.)


def select(candidates):
    eligible = [r for r in candidates if r['gain']>0 and r['pair_gain']>=0 and sum(g>=0 for g in r['fold_gains'])>=4]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r['pair_gain'], r['gain'], -r['calls'], -len(r['columns']), r['penalty'], r['threshold']))


def prepare():
    if (ART/'protocol.json').exists(): raise FileExistsError('already frozen')
    p, f = parent.protocol()
    status = json.loads((COLLECT/'status.json').read_text())
    if status['status']!='complete' or sha256(COLLECT/'raw.jsonl')!=status['raw_sha256']: raise ValueError('collect changed')
    fit = read_jsonl(parent.ART/'fit.jsonl')
    excluded_rows = read_jsonl(parent.TEACHER/'selection.jsonl') + sum([read_jsonl(parent.ART/(n+'.jsonl')) for n in ('fit','validation','smoke')], [])
    labels = {r['question_id']: r for r in read_jsonl(p['labels'])}
    items = read_jsonl(INPUTS/'inputs.jsonl')
    held = parent.sample_sources(items, labels, {r['source_group'] for r in excluded_rows}, 22, SEED, 'held')
    calibration = read_jsonl(parent.ART/'calibration.jsonl')
    for key in ('source_group','image_sha256','pair_id'):
        a = {r[key] for r in held}
        if a & {r[key] for r in excluded_rows+calibration}: raise ValueError('held overlap')
    ART.mkdir(exist_ok=True)
    for n, rows in [('held',held),('calibration',calibration),('live',held[:16])]: write_jsonl(ART/(n+'.jsonl'),rows)
    folds = np.empty(len(fit)//2, dtype=int)
    for rank, pair in enumerate(np.random.default_rng(SEED).permutation(len(folds))): folds[pair] = rank%5
    write_jsonl(ART/'folds.jsonl',[dict(question_id=r['question_id'], source_group=r['source_group'], fold=int(folds[i//2])) for i,r in enumerate(fit)])
    bindings=[]; provider=Replay(p)
    for r in held:
        if sha256(r['image'])!=r['image_sha256'] or not labels[r['question_id']]['accepted']: raise ValueError('input changed')
        bindings.append(dict(question_id=r['question_id'],tool=provider(r['image'],r['question'])))
    write_jsonl(ART/'bindings.jsonl',bindings)
    write_json(ART/'protocol.json',dict(version='conservative_router_v1',seed=SEED,
        files={n:sha256(ART/n) for n in ('held.jsonl','calibration.jsonl','live.jsonl','folds.jsonl','bindings.jsonl')},
        source_sha256=sha256(Path(__file__)), parent_protocol_sha256=sha256(parent.ART/'protocol.json'), collect_raw_sha256=status['raw_sha256'],
        grid=dict(columns=[list(range(32,37)),list(range(32,39)),list(range(39))],penalty=[.02,.2,2.],threshold=[0.,.02,.05]),
        algorithm='exact float64 ridge mean squared T-D correctness gain; unpenalized intercept; training-fold-only normalization; clip standardized features +/-8',
        selection='5 source folds; eligible OOF question gain>0, pair gain>=0, >=4 folds nonnegative question gain; maximize pair gain then question gain, fewer calls, fewer dimensions, stronger penalty, larger threshold; else no-call',
        control='same chosen hyperparameters/fit features; complete pair-shuffled utility targets with seed20261107; no separate control selection',
        held='176 questions/88 sources unused by prior router or Control SFT; historical base training exposure remains',
        evaluate='held176 and calibration106 all six actual D/T/O/ROUTER/SHUFFLE/ROUTER_O generations; live first16 held questions, not outcome-selected',
        gate='held and calibration Router correct>D and Shuffle, pair>=D and Shuffle; Router correct>=Router_O on held (relaxed prospective geometry attribution, equality not proof of geometry); calls>0 and <all on both; online >=1 available autonomous call with exact selected answer/status agreement; subsequent real RL sampling/update/reload still required',
        evidence_verified=False,resume_supported=False))
    return dict(protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f=parent.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(Path(__file__))!=c['source_sha256'] or sha256(parent.ART/'protocol.json')!=c['parent_protocol_sha256']: raise ValueError('source/protocol changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h: raise ValueError('changed '+n)
    return p,f,c


def fit():
    p,f,c=protocol()
    if sha256(COLLECT/'raw.jsonl')!=c['collect_raw_sha256']: raise ValueError('fit data changed')
    rows=read_jsonl(COLLECT/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
    items=read_jsonl(parent.ART/'fit.jsonl');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    x=np.asarray([by[r['question_id'],'D']['feature']['features'] for r in items])
    d=np.asarray([by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    t=np.asarray([by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int);y=t-d
    folds=np.asarray([r['fold'] for r in read_jsonl(ART/'folds.jsonl')]);candidates=[];oof=[]
    for columns in c['grid']['columns']:
        for penalty in c['grid']['penalty']:
            scores=np.zeros(len(x))
            for fold in range(5):
                h=ridge(x[folds!=fold],y[folds!=fold],columns,penalty);h['threshold']=0.
                scores[folds==fold]=[predict(h,v)['score'] for v in x[folds==fold]]
            for threshold in c['grid']['threshold']:
                calls=scores>threshold;result=d+calls*y
                record=dict(candidate=len(candidates),columns=columns,penalty=penalty,threshold=threshold,
                    gain=int((result-d).sum()),pair_gain=int(np.prod(result.reshape(-1,2),axis=1).sum()-np.prod(d.reshape(-1,2),axis=1).sum()),
                    calls=int(calls.sum()),fold_gains=[int(((result-d)[folds==k]).sum()) for k in range(5)])
                candidates.append(record);oof.append(dict(candidate=record['candidate'],scores=scores.tolist(),calls=calls.tolist()))
    chosen=select(candidates);dest=ART/'heads';dest.mkdir(exist_ok=False)
    indices=np.asarray([[2*i,2*i+1] for i in np.random.default_rng(SEED).permutation(len(x)//2)]).ravel()
    for arm,target in [('Router',y),('Shuffle',y[indices])]:
        h=dict(no_call=True) if chosen is None else dict(ridge(x,target,chosen['columns'],chosen['penalty']),threshold=chosen['threshold'],no_call=False)
        h.update(version='conservative_utility_v1',arm=arm,protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
        write_json(dest/(arm+'.json'),h)
        if [predict(h,v) for v in x]!=[predict(json.loads((dest/(arm+'.json')).read_text()),v) for v in x]: raise ValueError('reload mismatch')
    result=dict(selected=chosen,candidates=candidates,shuffle_indices=indices.tolist(),fit_questions=len(x),positive=int((y>0).sum()),negative=int((y<0).sum()),saved_reload_exact=True,
        head_sha256={a:sha256(dest/(a+'.json')) for a in ('Router','Shuffle')},protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
    write_json(ART/'selection.json',result);write_jsonl(ART/'oof.jsonl',oof);return result


def run(output,action):
    p,f,c=protocol();selection=json.loads((ART/'selection.json').read_text())
    heads={a:json.loads((ART/'heads'/(a+'.json')).read_text()) for a in ('Router','Shuffle')}
    for a in heads:
        if sha256(ART/'heads'/(a+'.json'))!=selection['head_sha256'][a]: raise ValueError('head changed')
    gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),selection_sha256=sha256(ART/'selection.json'),
        head_sha256=selection['head_sha256'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);count=0
    try:
        policy=load_policy(p,f['answer_adapter']['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256']: raise ValueError('answer weights changed')
        cfg['loaded_lora_sha256']=actual;write_json(out/'config.json',cfg)
        items=read_jsonl(ART/'live.jsonl') if action=='live' else read_jsonl(ART/'held.jsonl')+read_jsonl(ART/'calibration.jsonl')
        provider=OnlineTool(p,out) if action=='live' else Replay(p)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']: raise ValueError('image changed')
                feat=parent.extract(policy,item,out);scores={a:predict(h,feat['features']) for a,h in heads.items()};cached=None
                modes=('D','ROUTER') if action=='live' else ('D','T','O','ROUTER','SHUFFLE','ROUTER_O')
                for mode in modes:
                    selected=mode
                    if mode in ('ROUTER','SHUFFLE','ROUTER_O'):
                        selected=('O' if mode=='ROUTER_O' else 'T') if scores['Shuffle' if mode=='SHUFFLE' else 'Router']['call'] else 'D'
                    tool=None
                    if selected!='D':
                        if action=='live': tool=provider(item['image'],item['question'])
                        else:
                            if cached is None: cached=provider(item['image'],item['question'])
                            tool=cached
                    h=parent.make_history(item,selected,tool,out);raw=policy.generate(h,256,FORCED_PREFIX);parsed,error=parse_action(raw['text'])
                    row=dict(question_id=item['question_id'],pair_id=item['pair_id'],cohort=item['cohort'],mode=mode,selected=selected,feature=feat,scores=scores,history=h,raw=raw,tool=tool,
                        semantic_answer=parsed.get('semantic_answer') if parsed else None,reason=error,evidence_verified=False)
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*len(modes)))
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if final!=actual: raise ValueError('answer model mutated')
        result=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write_json(out/'status.json',result);return result
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','fit','evaluate','live']);parser.add_argument('--output');args=parser.parse_args()
    if args.action in ('evaluate','live') and not args.output: parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else fit() if args.action=='fit' else run(args.output,args.action),ensure_ascii=False))
