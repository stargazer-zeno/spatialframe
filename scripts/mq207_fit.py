"""Fit MQ207 signed yaw supervision and controls before opening paired scores.

python -B scripts/mq207_fit.py MQ81 MQ172 MQ205 NEW_DIR [--shared]
Read synchronized 3D training joints and sealed automatic inputs. Save both
camera models for each input without assigning a camera to any test image.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq180_data import require,receipt,dump,digest,same,sign,prepare
from mq180_fit import RIDGE,SEED
from mq193_fit import table
from mq205_lock import code as previous,seal,sources,ROUTES

from mq180_data import loaded,load_data,INPUT,SEAL,JOINTS,LABELS
from mq207_geometry import design,moments,permutation,STEP,DELTA

PLAN = Path(__file__).resolve().parents[1]/"reports/mq207_tangent/protocol.md"
PIN = "d877f8f26dff30a9bb864f817a6ac5576106e47627de8a818feaaccff6051248"
CROSS = "768701f19af53e116ee578a0785ae5700dd3dfe446dceb61653fae1199f54345"
CAPTURE = "6fab7f0ed1eedaebeac3030488489e1bcfa22ea63f032fa84fa9f380d9e527b9"
VIEWS = ((0,1),(1,2))
METHODS = ("base","derivative","smooth","shift","augment")


def code():
    require(digest(PLAN)==PIN and RIDGE==.001 and SEED==20270102,"protocol")
    return previous()+[PIN,SEAL,INPUT,CROSS,CAPTURE]+sources(
        "81_views","172_input","180_fit","193_fit","207_geometry","207_fit")


def inputs(knee,torso,cross):
    d = loaded(torso/"input",INPUT)
    joints = load_data(knee/"data")
    for key in ("subject","frame","clip","E","K"):
        same(d[key],joints[key])
    same(d["x"][:,:2],joints["x"][:,:2])
    require(JOINTS==("left_ankle","right_ankle","left_knee","right_knee") and
            LABELS[4:]==("left_hip","right_hip","left_shoulder","right_shoulder"),"joints")
    d["world"] = np.concatenate((d["x"],joints["x"][:,2:]),1)[:,[6,7,4,5,8,9,0,1]]
    require(d["world"].shape==(81097,8,3) and d["ok"].all() and joints["ok"].all()
            and np.isfinite(d["world"]).all(),"training source")
    same(np.unique(d["subject"]),np.arange(13))
    require(receipt(cross/"blind",CROSS,previous())["parent"]==CAPTURE,"frozen poses")
    a = table(cross/"blind/votes.npz")
    same(a["subject"],np.repeat(np.arange(13),20))
    same(a["good"],a["ids"]>0)
    x,ok,_,_ = prepare(a["uv"],a["joint_ok"])
    same(x,a["x"])
    same(ok,a["good"])
    require(a["x"].shape==(2,260,16),"automatic poses")
    return d,a


def keys(held,pair):
    require(0<=held<13 and pair in VIEWS,"fold")
    return [(h,c) for h in range(13) if h!=held for c in pair]


def solve(t,parts):
    g,h,d,r,m,ga,ha = (sum(group) for group in zip(*parts,strict=True))
    n = g[-1,-1]
    mean = g[:-1,-1]/n
    sd = (g.diag()[:-1]/n-mean.square()).clamp_min(0).sqrt()
    sd = t.where(sd<1e-8,1.,sd)
    tr = t.eye(len(g),dtype=g.dtype,device=g.device)
    penalty = tr*RIDGE
    penalty[-1,-1] = 0
    tr[:-1,:-1].diagonal().copy_(1/sd)
    tr[-1,:-1] = -mean/sd
    def fit(gram,rhs):
        normal = tr.T@gram@tr/n+penalty
        return tr@t.linalg.solve(normal,tr.T@rhs/n)
    more = fit(g+DELTA**2*d,t.stack((h+DELTA**2*r,h,h+DELTA**2*m),1))
    return t.cat((fit(g,h)[:,None],more,fit(ga,ha)[:,None]),1)


def run(t,d,a,shared):
    start = monotonic()
    blocks,stats = {},[]
    def gpu(x):
        return t.as_tensor(x,device="cuda")
    for h in range(13):
        tick = monotonic()
        ix = np.flatnonzero(d["subject"]==h)
        world = gpu(d["world"][ix])
        index = gpu(permutation(d["clip"][ix],d["frame"][ix]))
        for c in range(3):
            e = gpu(d["E"][h,c])
            q = world@e[:,:3].T+e[:,3]
            block,err,bad = moments(t,q,gpu(d["K"][h,c]),index)
            blocks[h,c] = block
            stats.append(dict(subject=h,camera=c,rows=len(ix),fallback=bad,error=err))
        require(t.cuda.mem_get_info()[0]>=4*2**30,"reserve")
        if shared:
            sleep(max(.1,4*(monotonic()-tick)))
    test = design(t,gpu(a["x"]))
    raw = np.full((5,2,2,260),np.nan)
    weights,counts = [],[]
    for h in range(13):
        ix = np.flatnonzero(a["subject"]==h)
        models = []
        count = 2*int((d["subject"]!=h).sum())
        for v,pair in enumerate(VIEWS):
            parts = [blocks[k] for k in keys(h,pair)]
            require(float(sum(b[0][-1,-1] for b in parts))==count,"view count")
            w = solve(t,parts)
            models.append(w.cpu().numpy())
            raw[:,v][:,:,ix] = (test[:,gpu(ix)]@w).permute(2,0,1).cpu().numpy()
        weights.append(models)
        counts.append(count)
    params = np.array(weights)
    require(np.isfinite(params).all() and np.isfinite(raw).all(),"fits")
    work = dict(folds=counts,blocks=stats,models=130,views=VIEWS,methods=METHODS,
                ridge=RIDGE,seed=SEED,step=STEP,delta=DELTA,seconds=monotonic()-start,
                automatic=int(raw.size),fallback=sum(s["fallback"] for s in stats),
                max_error=max(s["error"] for s in stats),
                peak_mib=t.cuda.max_memory_allocated()/2**20)
    return dict(params=params,raw=raw,pred=np.where(a["good"],sign(raw),0),
                valid=a["good"],body=a["pred"][:,:,1],who=a["subject"]),work


def fit(knee,torso,cross,out,shared=False):
    import torch
    ver = code()
    d,a = inputs(knee,torso,cross)
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"single card")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=16*2**30,"free memory")
    torch.cuda.set_per_process_memory_fraction(8*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),pid=os.getpid(),
        uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=8,tf32=False,
        seed=SEED,ridge=RIDGE,dtype="float64",routes=ROUTES,torch=torch.__version__,
        python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    with torch.inference_mode():
        data,stats = run(torch,d,a,shared)
    np.savez(out/"fitted.npz",**data)
    dump(out/"work.json",stats)
    print({k:v for k,v in stats.items() if k!="blocks"})
    seal(out,ver,parent=CROSS)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("knee","torso","cross","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--shared",action="store_true")
    fit(**vars(cli.parse_args()))
