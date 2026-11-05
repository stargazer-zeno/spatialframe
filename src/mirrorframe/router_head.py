"""Train small frozen-answer utility heads and serialize exact routing policy.

Usage: python -m mirrorframe.router_head --run COLLECT_RUN. Only fit cohort gold
enters optimization; validation/calibration never tune weights or thresholds.
Outputs Router/Shuffle heads, optimizer logs and immutable source identities.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,sha256


def load_head(path):
    path=Path(path);h=json.loads(path.read_text())
    manifest=path.parent/'training.json'
    if manifest.exists():
        expected=json.loads(manifest.read_text())['summaries'][h['arm']]['head_sha256']
        if sha256(path)!=expected:raise ValueError('head changed after training')
    if h['version']!='utility_head_v1' or len(h['weight'])!=39 or len(h['mean'])!=39 or len(h['std'])!=39:raise ValueError('invalid head')
    return h


def predict(head,features):
    x=np.asarray(features,dtype=np.float64)
    if x.shape!=(39,) or not np.isfinite(x).all():raise ValueError('invalid features')
    z=np.clip((x-np.asarray(head['mean']))/np.asarray(head['std']),-8,8)
    score=float(z@np.asarray(head['weight'])+head['bias'])
    prob=float(1/(1+np.exp(-np.clip(score/.1,-60,60))))
    return dict(score=score,probability=prob,call=score>0.)


def optimize(x,y,steps=400):
    """Identical zero initialization and full-batch Adam for both target arms."""
    import torch
    torch.set_num_threads(4)
    x=torch.tensor(x,dtype=torch.float64);y=torch.tensor(y,dtype=torch.float64)
    w=torch.nn.Parameter(torch.zeros(x.shape[1],dtype=torch.float64));b=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    optimizer=torch.optim.Adam([w,b],lr=.01);records=[]
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True);pred=x@w+b
        mse=((pred-y)**2).mean();loss=mse+.02*(w*w).sum();loss.backward()
        norm=float(torch.sqrt((w.grad*w.grad).sum()+b.grad*b.grad));optimizer.step()
        records.append(dict(step=step+1,loss=float(loss.detach()),mse=float(mse.detach()),gradient_norm=norm,lr=.01))
    return w.detach().numpy(),float(b.detach()),records


def fit(run):
    from .decoupled_router import ART,protocol,SEED
    p,f=protocol();run=Path(run).resolve();status=json.loads((run/'status.json').read_text())
    if status['status']!='complete' or status['raw_sha256']!=sha256(run/'raw.jsonl'):raise ValueError('incomplete collect')
    if json.loads((run/'config.json').read_text())['smoke']:raise ValueError('smoke cannot train formal heads')
    rows=read_jsonl(run/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
    selected=read_jsonl(ART/'fit.jsonl');validation=read_jsonl(ART/'validation.jsonl')
    if len(rows)!=3*(len(selected)+len(validation)) or len(by)!=len(rows):raise ValueError('duplicate/incomplete collect')
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    x=np.asarray([by[r['question_id'],'D']['feature']['features'] for r in selected])
    y=np.asarray([int(by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']]['semantic_answer'])-int(by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']]['semantic_answer']) for r in selected],dtype=np.float64)
    mean=x.mean(0);std=np.maximum(x.std(0),1e-6);z=np.clip((x-mean)/std,-8,8)
    pairs=[]
    for i in range(0,len(selected),2):
        if selected[i]['pair_id']!=selected[i+1]['pair_id'] or [r['frame'] for r in selected[i:i+2]]!=['body','screen']:raise ValueError('pair order')
        pairs.append([i,i+1])
    permutation=np.random.default_rng(SEED).permutation(len(pairs));indices=np.asarray([j for idx in permutation for j in pairs[idx]])
    dest=ART/'heads';dest.mkdir(exist_ok=False);summaries={}
    for arm,target in [('Router',y),('Shuffle',y[indices])]:
        w,b,steps=optimize(z,target)
        if not np.isfinite(w).all() or not np.isfinite(b) or float(np.abs(w).sum()+abs(b))<=0:raise ValueError('no effective head update')
        h=dict(version='utility_head_v1',arm=arm,weight=w.tolist(),bias=b,mean=mean.tolist(),std=std.tolist(),temperature=.1,threshold=0.,feature_dimension=39,
            protocol_sha256=sha256(ART/'protocol.json'),answer_adapter=f['answer_adapter'],fit_raw_sha256=sha256(run/'raw.jsonl'),evidence_verified=False)
        write_json(dest/(arm+'.json'),h);write_jsonl(dest/(arm+'_steps.jsonl'),steps)
        restored=load_head(dest/(arm+'.json'));before=[predict(h,v) for v in x];after=[predict(restored,v) for v in x]
        if before!=after:raise ValueError('head save/reload mismatch')
        summaries[arm]=dict(steps=len(steps),positive_gradient_steps=sum(s['gradient_norm']>0 for s in steps),parameter_l1_change=float(np.abs(w).sum()+abs(b)),head_sha256=sha256(dest/(arm+'.json')),final_loss=steps[-1]['loss'],fit_calls=sum(r['call'] for r in before),saved_reload_exact=True)
    write_json(dest/'training.json',dict(status='complete',fit_questions=len(selected),fit_pairs=len(pairs),positives=int((y>0).sum()),negatives=int((y<0).sum()),ties=int((y==0).sum()),
        shuffle_indices=indices.tolist(),source_run=str(run),raw_sha256=sha256(run/'raw.jsonl'),summaries=summaries,evidence_verified=False))
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);print(json.dumps(fit(parser.parse_args().run)))
