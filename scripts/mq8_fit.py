"""Small supervised residual-head experiment on frozen features. Run on one GPU.

python -B scripts/mq8_fit.py RUN MODEL_OUTPUT NEW_OUTPUT
No validation metrics are used; all arms share identical source folds and starts.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from mq8_data import DATA, digest, dump
from mq8_read import read_scores, targets, teacher

ARMS=("answer","teacher","permuted","repeat","identity","action","word")
SEEDS=(17,29,43)


def shuffle_by_answer(z,y):
    out=z.clone()
    for label in (0,1):
        mask=y==label
        out[mask]=torch.roll(z[mask],1)
    return out


def joint(p,r):
    return p*(1-r)+(1-p)*r


class Head(nn.Module):
    def __init__(self, dim, device):
        super().__init__()
        self.coef=nn.Parameter(torch.randn(2,dim,device=device)*.02)
        self.bias=nn.Parameter(torch.zeros(2,device=device))
        self.scale=nn.Parameter(torch.ones(2,device=device))

    def forward(self,h,x):
        return (h*self.coef.unsqueeze(0)).sum(-1)+x*self.scale+self.bias


def fit(h,x,y,z,arm,seed):
    # Arguments contain only this fold's training records.
    torch.manual_seed(seed)
    center=h.mean(0,keepdim=True)
    h=F.normalize(h-center,dim=-1)
    net=Head(h.shape[-1],h.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.02,weight_decay=.01)
    if arm=="permuted":
        z=shuffle_by_answer(z,y)
    action=(z!=y).float()
    trace=[]
    for step in range(80):
        a,b=net(h,x).unbind(1)
        prob=joint(a.sigmoid(),b.sigmoid())
        loss=F.binary_cross_entropy(prob.clamp(1e-6,1-1e-6),y)
        if arm=="word":
            loss=F.binary_cross_entropy_with_logits(a,y)
        if arm=="repeat":
            loss=2*loss
        if arm in ("teacher","permuted","action"):
            loss=loss+.5*F.binary_cross_entropy_with_logits(a,action)
        if arm in ("teacher","permuted","identity"):
            loss=loss+.5*F.binary_cross_entropy_with_logits(b,z)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0,19,39,59,79):
            trace.append(float(loss.detach()))
    assert np.isfinite(trace).all()
    return net,center,trace


@torch.no_grad()
def infer(net,center,h,x,word):
    a,b=net(F.normalize(h-center,dim=-1),x).sigmoid().unbind(1)
    pred=a if word else joint(a,b)
    return torch.stack((pred,a,b),dim=1).cpu().numpy()


def run(root,location,out):
    start=time.monotonic()
    out.mkdir()
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,valid,choices,words,colors=read_scores(root,location)
    ids=[r["id"] for r in rows]
    groups=[r["group"] for r in rows]
    folds=np.array([r["fold"] for r in rows])
    assert len(set(groups))==len(rows) and set(folds)==set(range(4))
    y=targets(rows,DATA)
    z=teacher(root,ids,valid)
    with np.load(location/"features.npz",allow_pickle=False) as features:
        assert ids==list(features['ids'])
        h=np.stack([features["act0"],features["idn0"]],axis=1)
        w=np.repeat(features["word0"][:,None,:],2,axis=1)
    as_tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
    h,w,x,v=map(as_tensor,(h,w,colors.mean(2),np.repeat(words[:,0:1],2,axis=1)))
    meta=dict(device=torch.cuda.get_device_name(0),host=os.uname().nodename,torch=torch.__version__,
              pid=os.getpid(),inputs=digest(location/"seal.json"),teacher=digest(root/"teacher.jsonl"),
              labels=digest(DATA/"train_gold.jsonl"),seeds=SEEDS,arms=ARMS,
              code={n:digest(Path(__file__).parent/n) for n in ("mq8_fit.py","mq8_read.py","mq8_data.py")},
              protocol=[digest(root/p) for p in ("protocol.md","details.md")])
    dump(out/"config.json",meta)
    predictions=np.full((len(ARMS),len(SEEDS),len(rows),3),np.nan,dtype=float)
    state={}
    stats=[]
    for k in range(4):
        print("train fold",k,flush=True)
        for j,seed in enumerate(SEEDS):
            for i,arm in enumerate(ARMS):
                word=arm=="word"
                hh,xx=(w,v) if word else (h,x)
                keep=np.ones(len(rows),bool) if word else valid
                tr=np.flatnonzero((folds!=k)&keep)
                test=np.flatnonzero((folds==k)&keep)
                assert not set(tr)&set(test) and len(test)>0 and len(tr)>0
                net,c,trc=fit(hh[tr],xx[tr],as_tensor(y[tr]),as_tensor(z[tr]),arm,seed)
                predictions[i,j,test]=infer(net,c,hh[test],xx[test],word)
                if not word:
                    fallback=(folds==k)&~valid
                    predictions[i,j,fallback,0]=choices[fallback,0]
                    predictions[i,j,fallback,1:]=.5
                state[(k,seed,arm)]={**{p:t.detach().cpu() for p,t in net.state_dict().items()},
                                    'center':c.cpu()}
                stats.append(dict(fold=k,seed=seed,arm=arm,ntrain=len(tr),nvalid=len(test),loss=trc))
    assert np.isfinite(predictions).all()
    np.savez(out/"oof.npz",ids=ids,arms=ARMS,seeds=SEEDS,folds=folds,valid=valid,pred=predictions)
    dump(out/"steps.json",stats)
    torch.save(state,out/"heads.pt")
    seal=dict(models=len(stats),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
              files={f:digest(out/f) for f in ["config.json","oof.npz","steps.json","heads.pt"]})
    dump(out/"seal.json",seal)
    print("sealed",seal,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["root","features","out"]:
        p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.root,a.features,a.out)
