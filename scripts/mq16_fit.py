"""Fit small MQ16 linear probes only after both feature archives have sealed.

Run python -B scripts/mq16_fit.py RUN NEW_OUT on the compute host.
Writes fold-local coefficients and out-of-fold predictions. Raw image
transformations have no additional labels and never enter validation fits.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from mq8_data import DATA, digest, dump, read, checked
from mq10_crops import REVISIONS
import mq16_data as data
from mq16_features import MODES, SEED, TOKENS, PIXELS, BATCH

N = 1072
ART = ("config.json","states.npy","scores.npy","cost.json")
DEPTHS = ("mid","late","last")
FAMILIES = {"hand":324,"foot":245,"ear":213,"eye":131,"leg":124,"arm":35}


def load(p):
    return json.loads(p.read_bytes())


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def code(module):
    return digest(Path(__file__).with_name("mq16_"+module+".py"))


def check_archive(folder,model,public):
    meta = load(folder/"seal.json")
    require(meta["n"]==N and meta["contexts"]==N*len(MODES) and
            set(meta["files"])==set(ART), "prediction coverage")
    for f in ART:
        require(digest(folder/f)==meta["files"][f],"changed "+f)
    cfg = load(folder/"config.json")
    expected = dict(model=model, revision=REVISIONS[model],code=code("features"),jobs=public,
                    modes=list(MODES),labels=list(TOKENS),seed=SEED,pixels=PIXELS,
                    batch=BATCH,dtype="bfloat16",attention="sdpa")
    require(all(cfg[k]==v for k,v in expected.items()),"experiment identity")
    L=cfg["depths"][-1]
    require(cfg["depths"]==[L//2,3*L//4,L],"wrong depth")
    h=np.load(folder/"states.npy",mmap_mode="r",allow_pickle=False)
    z=np.load(folder/"scores.npy",allow_pickle=False)
    require(h.shape==(len(MODES),N,3,4096 if model=="Qwen3-VL-8B-Instruct" else 2560)
            and h.dtype==np.float16 and np.isfinite(h).all(),"invalid states")
    require(z.shape==(len(MODES),N,len(TOKENS)) and z.dtype==np.float32
            and np.isfinite(z).all(),"invalid scores")
    costs=load(folder/"cost.json")
    require(set(costs)==set(MODES) and all((costs[k]["visual"]==0)==(k=="text")
            and costs[k]["tokens"]>0 and costs[k]["seconds"]>0 for k in MODES),"cost mismatch")
    return h,z,cfg,meta,costs


def verify(run):
    plan=run/"plan"
    seal=load(plan/"seal.json")
    require(seal["seed"]==SEED and seal["n"]==N and seal["code"]==code("data")
            and seal["manifest"]==digest(DATA/"manifest.json"),"plan mismatch")
    rows=checked(plan,"public.jsonl","seal.json")
    idx=checked(plan,"index.jsonl","seal.json")
    require(len(rows)==len(idx)==N and len(set(j["id"] for j in idx))==N,"row count")
    archives={m:check_archive(run/m,m,seal["files"]["public.jsonl"]) for m in REVISIONS}
    # No target lookup above this line.
    meta=load(DATA/"manifest.json")["outputs"]
    names=("train_inputs.jsonl","train_gold.jsonl","sources.jsonl")
    require(all(meta[f]==digest(DATA/f) for f in names),"training asset hash")
    q,g,s=({r["id"]:r for r in read(DATA/f)} for f in names)
    ids=sorted((k for k,r in q.items() if g[k]["family"]=="human2" and
                data.PART.match(r["question"]) and not data.SIDE.search(r["question"])),key=data.key)
    require(ids==[j["id"] for j in idx],"selection/order mismatch")
    folds=data.split([(q[k],s[k]) for k in ids])
    require(Counter(folds)=={k:268 for k in range(4)},"fold sizes")
    for i,k in enumerate(ids):
        require(rows[i]["question"]==q[k]["question"] and rows[i]["options"]==q[k]["options"]
                and rows[i]["sha"]==s[k]["image_sha256"] and idx[i]["group"]==s[k]["source_group"]
                and idx[i]["fold"]==folds[i] and idx[i]["part"]==data.PART.match(q[k]["question"])[1].lower()
                and [x[2:].strip() for x in q[k]["options"]]==["Left","Right"]
                and g[k]["answer"] in ("A","B"),"source alignment")
    y=np.array([1 if g[k]["answer"]=="B" else -1 for k in ids])
    require(Counter(j["part"] for j in idx)==FAMILIES,"body-part counts")
    return rows,idx,y,np.array(folds),archives,meta


def components(i,h,r,v):
    return {"X":(i-h-r+v)/4, "Y":(i+h-r-v)/4, "P":(i-h+r-v)/4,
            "roll":(i-r)/2}


def ridge(x,y,penalties=()):
    """Solve the stated sum-of-squares objective with a free intercept."""
    mean=x.mean(0)
    x=x-mean
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    require(scale>0 and np.isfinite(scale),"degenerate training features")
    a=np.vstack([x,*penalties])/scale
    b=np.zeros(len(a))
    b[:len(y)]=y-y.mean()
    kernel=a@a.T
    kernel.flat[::len(kernel)+1]+=1.
    w=a.T@np.linalg.solve(kernel,b)/scale
    return w,float(y.mean()-mean@w)


def direct(scores):
    z={m:scores[j].astype(float) for j,m in enumerate(MODES)}
    f=z["native"][:,1]-z["native"][:,0]
    rev=z["swap"][:,0]-z["swap"][:,1]
    w=z["word"]
    return dict(native=f,swap=rev,ensemble=(f+rev)/2,text=z["text"][:,1]-z["text"][:,0],
                word=np.logaddexp(w[:,4],w[:,5])-np.logaddexp(w[:,2],w[:,3]),
                capital=w[:,4]-w[:,2],lower=w[:,5]-w[:,3])


def regress(h,y,folds):
    """Use the same training rows, feature scale, targets and ridge for every arm."""
    margins={}
    weights={}
    for k in range(4):
        train=folds!=k
        test=~train
        margins.setdefault("majority",np.zeros(len(y)))[test]=y[train].mean()
        for depth,tag in enumerate(DEPTHS):
            def at(mode):
                return h[MODES.index(mode),:,depth].astype(np.float64)
            x,txt=at("native"),at("text")
            def fit(name,base,penalty=()):
                w,b=ridge(base[train],y[train],penalty)
                weights[f"{name}_{k}"]=np.r_[w,b]
                margins.setdefault(name,np.zeros(len(y)))[test]=base[test]@w+b
                return w,b
            w,b=fit(tag,x)
            margins.setdefault(tag+"_noimg",np.zeros(len(y)))[test]=txt[test]@w+b
            fit(tag+"_text",txt)
            fit(tag+"_word",at("word"))
            if tag=="last":
                c=components(x[train],at("h")[train],at("r")[train],at("v")[train])
                for mode in ("X","Y","P","XY","roll"):
                    keys=("X","Y") if mode=="XY" else (mode,)
                    fit("pen_"+mode,x,[c[t] for t in keys])
    return margins,weights


def fit(run,out):
    start=time.monotonic()
    rows,idx,y,folds,archives,meta=verify(run)
    out.mkdir()
    files={}
    for m,(h,z,*_) in archives.items():
        margins=direct(z)
        pred,weights=regress(h,y,folds)
        margins.update(pred)
        for name,d in (("margins",margins),("weights",weights)):
            require(all(np.isfinite(v).all() for v in d.values()),"invalid fit")
            f=out/(m+"."+name+".npz")
            np.savez(f,**d)
            files[f.name]=digest(f)
        print(m,len(margins),len(weights),round(time.monotonic()-start,1),flush=True)
    dump(out/"seal.json",dict(code=code("fit"),seed=SEED,python=sys.version.split()[0],
         numpy=np.__version__,seconds=time.monotonic()-start,files=files,assets=meta,
         inputs=digest(run/"plan"/"seal.json"),
         sources={m:digest(run/m/"seal.json") for m in archives}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    fit(args.run,args.out)
