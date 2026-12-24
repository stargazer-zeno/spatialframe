"""Post-hoc replay of sealed v5 development heads. Never used for training.

Usage: python scripts/v5_diagnose.py --run PPU_RUN --data CARS --out FILE
Reads cached features, checks final predictions, and only then uses synthetic
training/development geometry to replace one factor at a time on the CPU.
These oracle substitutions are diagnosis, not deployable predictions.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import v5_probe as vp


def replace(state, d, f):
    """Return oracle displacement and orientation replacements, keeping every question."""
    shape = state.shape[:-2] + (2,)
    pd, pf = state.unbind(-2)
    td = d.repeat_interleave(2,dim=1)[:,None].expand(shape)
    tf = f.repeat(1,2,1)[:,None].expand(shape)
    return {
        'mean_displacement_cos': F.cosine_similarity(pd,td,dim=-1).mean().item(),
        'mean_heading_cos': F.cosine_similarity(pf,tf,dim=-1).mean().item(),
    }, {name: (vp.frame.logits(torch.stack((a,b),dim=-2)) > 0).long()
        for name, a,b in [('true_displacement',td,pf), ('true_heading',pd,tf), ('true_both',td,tf)]}


def metrics(pred,y):
    hit = pred==y
    return dict(correct=int(hit.sum()), total=hit.numel(), four=int(hit.all(-1).sum()),
                units=hit.shape[0]*2, constant=int((pred==pred[...,:1]).all(-1).sum()))


def verify_rows(path, ids, pred, hashes):
    if vp.digest(path)!=hashes[path.name]:
        raise ValueError('changed predictions')
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    if [r['id'] for r in rows]!=ids or [r['pred'] for r in rows]!=pred.tolist():
        raise ValueError(f'CPU predictions differ from sealed output: {path.name}')


@torch.inference_mode()
def run(root,data):
    fit,digest=vp.read_checkpoint(root/'fit')
    meta=json.loads((root/'pred/summary.json').read_text())
    config=fit['config']
    if digest!=meta['checkpoint_sha256'] or meta['epoch']!=fit['epoch']:
        raise ValueError('checkpoint mismatch')
    if config['code']!={p.name:vp.digest(p) for p in (Path(vp.__file__),Path(vp.frame.__file__))}:
        raise ValueError('code mismatch')
    result={'checkpoint_sha256':digest,'torch_cpu':str(torch.__version__),'exploratory':True}
    for split in ('train','dev'):
        ids,x,direct,binding,hashes=vp.cache(root/'cache-vlm'/split)
        required=config if split=='train' else meta['config']
        if binding!=config['binding'] or hashes!=required['files']:
            raise ValueError('invalid cache identity')
        if split=='train' and (ids!=config['train_ids'] or vp.digest(data/'train.jsonl')!=config['gold_sha256']):
            raise ValueError('changed training manifest')
        if split=='dev' and set(ids).intersection(config['train_ids']):
            raise ValueError('training overlap')
        states,preds={},dict(direct=direct)
        for arm in vp.OBJECTIVES:
            head=vp.make_head(arm,x.shape[-1],'cpu',config['seed'])
            head.load_state_dict(fit['heads'][arm])
            head.eval()
            states[arm]=torch.cat([head(batch) for batch in x.split(config['batch'])])
            preds[arm]=(vp.classify(arm,states[arm])>0).long()
        if split=='dev':
            for name,p in preds.items():
                verify_rows(root/'pred'/(name+'.jsonl'),ids,p,meta['files'])
        d,f,y=vp.supervision(data/(split+'.jsonl'),ids)
        result[split]={name:metrics(p,y) for name,p in preds.items()}
        for arm,state in states.items():
            if arm=='direct-mlp':
                continue
            cos,subs=replace(state,d,f)
            if not torch.equal(subs['true_both'],y):
                raise ValueError('oracle geometry does not reproduce the task')
            result[split][arm].update(cos, **{k:metrics(v,y) for k,v in subs.items()})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('run','data','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args()
    results=run(args.run,args.data)
    with args.out.open('x') as dst:
        print(json.dumps(results,ensure_ascii=False,allow_nan=False,indent=2),file=dst)
    for split in ('train','dev'):
        for arm,rec in results[split].items():
            print(split,arm,rec['correct'],rec['four'],
                  *(rec.get(k) for k in ('mean_displacement_cos','mean_heading_cos')),
                  *(rec.get(k,{}).get('correct') for k in ('true_displacement','true_heading')))
