"""MQ206 camera readouts on matched sets of training views. No test scores.

python -B scripts/mq206_fit.py MQ180 MQ205 NEW_DIR [--shared]
Train with person-disjoint folds. Save both predictions on every automatic input
without choosing a model by camera, reading evaluation rows or matching locations.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq180_data import require,receipt,versions,dump,digest,same,sign,prepare
from mq180_fit import RIDGE,SEED
from mq181_apply import TRAIN,FIT
from mq193_fit import table
from mq205_lock import code as previous,seal,sources,ROUTES

PLAN = Path(__file__).resolve().parents[1]/"reports/mq206_cameras/protocol.md"
PIN = "62fef85929116a4e86ea108d8812ef931a5e221aad60a0668d81c8efce8f78ae"
CROSS = "768701f19af53e116ee578a0785ae5700dd3dfe446dceb61653fae1199f54345"
CAPTURE = "6fab7f0ed1eedaebeac3030488489e1bcfa22ea63f032fa84fa9f380d9e527b9"
VIEWS = ((0,1),(1,2),(0,1,2))


def code():
    require(digest(PLAN)==PIN and RIDGE==.001 and SEED==20270102,"protocol")
    return previous()+[PIN,TRAIN,FIT,CROSS,CAPTURE]+sources("180_fit","193_fit","206_fit")


def inputs(old,cross):
    receipt(old/"panel",TRAIN,versions())
    require(receipt(cross/"blind",CROSS,previous())["parent"]==CAPTURE,"frozen poses")
    a = table(cross/"blind/votes.npz")
    same(a["subject"],np.repeat(np.arange(13),20))
    same(a["good"],a["ids"]>0)
    x,ok,_,_ = prepare(a["uv"],a["joint_ok"])
    same(x,a["x"])
    same(ok,a["good"])
    with np.load(old/"panel/fit.npz",allow_pickle=False) as f:
        d = {k:f[k] for k in ("features","targets","subject","complete")}
    same(np.unique(d["subject"]),np.arange(13))
    require(d["features"].shape==(81097,3,16) and d["targets"].shape==(81097,3,2)
            and a["x"].shape==(2,260,16) and d["complete"].dtype==bool,"arrays")
    return d,a


def fold(subject,complete,held):
    require(subject.shape==complete.shape and complete.dtype==bool and 0<=held<13,"split")
    keep = np.flatnonzero((subject!=held)&complete)
    require(len(set(subject[keep]))==12 and held not in subject[keep],"training subjects")
    return keep


def solve(torch,train,y):
    require(train.shape[:-1]==y.shape and train.shape[-1]==152
            and train.dtype==y.dtype==torch.float64,"training layout")
    m = train.mean((0,1))
    s = train.std((0,1),unbiased=False)
    s = torch.where(s<1e-8,1.,s)
    b = y.mean()
    x = ((train-m)/s).reshape(-1,152)
    t = (y-b).reshape(-1)
    gram = x.T@x/len(x)
    coef = torch.linalg.solve(gram+RIDGE*torch.eye(152,dtype=x.dtype,device=x.device),x.T@t/len(x))
    return m,s,coef,b


def run(torch,d,a,shared):
    start = monotonic()
    i,j = torch.triu_indices(16,16,device="cuda")
    def design(x):
        t = torch.as_tensor(x,device="cuda")
        return torch.cat((t,t[...,i]*t[...,j]),dim=-1)
    z = design(d["features"])
    target = torch.as_tensor(d["targets"][:,:,0],device="cuda")
    test = design(a["x"])
    out = np.full((3,2,260),np.nan)
    coeffs,logs = [],[]
    for h in range(13):
        t = monotonic()
        train = fold(d["subject"],d["complete"],h)
        ix = torch.as_tensor(train,device="cuda")
        use = np.flatnonzero(a["subject"]==h)
        view = torch.as_tensor(use,device="cuda")
        params = []
        for k,cols in enumerate(VIEWS):
            cams = torch.tensor(cols,device="cuda")
            u = z.index_select(0,ix).index_select(1,cams)
            y = target.index_select(0,ix).index_select(1,cams)
            m,s,w,b = solve(torch,u,y)
            val = ((test.index_select(1,view)-m)/s)@w+b
            out[k][:,use] = val.cpu().numpy()
            params.append([v.cpu().numpy() for v in (m,s,w,b)])
        coeffs.append(params)
        dt = monotonic()-t
        logs.append(dict(held=h,times=len(train),two=2*len(train),three=3*len(train),
                         automatic=len(use),seconds=dt))
        print("held",h,"training",len(train),"views",len(use),"seconds",round(dt,4))
        require(torch.cuda.mem_get_info()[0]>=4*2**30,"reserve")
        if shared:
            sleep(max(.1,4*dt))
    fit = {key:np.array([[model[j] for model in row] for row in coeffs])
           for j,key in enumerate(("mean","scale","coef","intercept"))}
    require(np.isfinite(out).all() and all(np.isfinite(v).all() for v in fit.values()),"finite")
    np.testing.assert_allclose(out[2],a["raw"][:,:,0],atol=1e-6,rtol=1e-10)
    pred = np.where(a["good"],sign(out),0)
    same(pred[2],a["pred"][:,:,0])
    work = dict(folds=logs,models=39,views=VIEWS,ridge=RIDGE,seed=SEED,seconds=monotonic()-start,
                automatic=int(out.size),control_gap_mm=float(abs(out[2]-a["raw"][:,:,0]).max()),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return dict(**fit,raw=out,pred=pred,valid=a["good"],body=a["pred"][:,:,1],
                who=a["subject"]),work


def fit(old,cross,out,shared=False):
    import torch
    ver = code()
    d,a = inputs(old,cross)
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
    print({k:v for k,v in stats.items() if k!="folds"})
    seal(out,ver,parent=CROSS)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("old","cross","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--shared",action="store_true")
    fit(**vars(cli.parse_args()))
