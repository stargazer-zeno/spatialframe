"""Align MQ181 poses with MQ183 depth signs and MQ184 frozen coefficients.

python -B scripts/mq185_data.py RUNS NEW_PANEL
Expose only normalized joints and local signs as observations for inference.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq150_data import run, array
from mq180_data import digest, dump, receipt, sign, require
from mq181_data import TAGS, versions as photo
from mq181_apply import frozen, sources as applied
from mq181_check import code as old_code, METHODS as OLD
from mq183_data import versions as windows
from mq183_measure import code as measured
from mq183_stats import sources as signed
from mq184_data import versions as prepared
from mq184_fit import code as trained, METHODS as FIT

PLAN = Path(__file__).resolve().parents[1]/"reports/mq185_photo/protocol.md"
PIN = "2f03c941ca819ee39700e9022baf4db0a54ccfc68b2a180313892a6d00d5db56"
PHOTO = "abb086d4f4107d91746b62f4d177440a1181decdd44de477b1eac59ceca7f5d2"
APPLY = "6199bc1f29fd6393d4428f9a31c0cdc9604619c73cac6fe4a05c842a85251ae1"
BLIND = "064e8fce38809cfbceaaf893a67fbdabca351be98f7ec6ff01d90936801399f9"
WINDOWS = "fcd91839ab358b85f68597810ebbc892ae9da932604f3e2ba8821724eefd74ed"
MEASURE = "86f9bc7cf96fb8d73c462dfbc3f4ebda1525f6db1e42ceb972a79c56eb5d97de"
SIGNS = "c2181c76d0521bcf6166aa71283e1063fa15fb95b2f846abf2a5fb74d0923ef9"
TRAIN = "b1428a325893ad68e6165f464178a9c9b77bd48a4227ac6b1f7c1e67918bfff7"
WEIGHTS = "b5f5d0bbb2816cd5ae7973a7a49b31e3efe55e4ca6ca2618adaf408016c460d7"
same = np.testing.assert_array_equal


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,PHOTO,APPLY,BLIND,WINDOWS,MEASURE,SIGNS,TRAIN,WEIGHTS,
            digest(Path(__file__))]+old_code()+signed()+trained()


def parameters(root):
    old = run(root,"180_frames")
    base = frozen(old)
    model = run(root,"184_noise")
    receipt(model/"panel",TRAIN,prepared())
    require(receipt(model/"fit",WEIGHTS,trained())["parent"]==TRAIN,"parameter source")
    cfg = json.loads((model/"fit/config.json").read_text())
    require(tuple(cfg["methods"])==FIT==("D","R","Y","T","F") and
            (cfg["keep"],cfg["flip"],cfg["ridge"])==(.75,.20,.001),"training")
    with np.load(model/"fit/learned.npz",allow_pickle=False) as a:
        coef = a["beta"]
    require(coef.shape==(13,5,2,17) and np.isfinite(coef).all(),"dimensions")
    same(coef[:,4,:,1:],0)
    return [*base,coef]


def geometry(root):
    prev = run(root,"183_signs")
    receipt(prev/"panel",WINDOWS,windows())
    require(receipt(prev/"measure",MEASURE,measured())["parent"]==WINDOWS,"windows")
    info = receipt(prev/"scored",SIGNS,signed())
    require(info["panel"]==WINDOWS and info["gpu"]==MEASURE,"measurement ancestry")
    g = array(prev/"panel/ledger.npz")
    raw = array(prev/"measure/trace.npz")
    saved = array(prev/"scored/signs.npz")
    for key in ("q","order"):
        same(saved[key],g[key])
    z = raw["signs"][:,0]
    stable = np.where(z[:,0]==z[:,1],z[:,0],0)
    same(stable,raw["stable"][:,0])
    same(saved["stable"][:,0],stable[:,:2])
    same(raw["signs"][:,0,:,2],g["old"])
    return g,stable


def align(d,g,stable,q,x):
    i = d["main"]
    m = g["q"]==q
    n = 18 if q else 67
    require(len(i)==n and len(set(i))==n and len(d["votes"])==(61 if q else 67),"rows")
    same(g["order"][m],np.arange(n))
    for key in ("sha","group","category"):
        same(d[key][i],g[key][m])
    same(d["unlinked"],g["unlinked"][m])
    same(d["uv"][:,4:8],g["xy"][m])
    same(d["sides"][:,:,0],g["old"][m])
    same(stable[m,2]*d["pol"],d["geo"][:,4])
    same(d["votes"],d["answer"][:,0])
    hip = d["uv"][:,2:4].mean(1)
    norm = np.linalg.norm(d["uv"][:,:2].mean(1)-hip,axis=1)
    keep = d["ok"]
    np.testing.assert_allclose((d["uv"][keep]-hip[keep,None])/norm[keep,None,None],
                               x[keep].reshape(-1,8,2),rtol=1e-12,atol=1e-12)
    same(x[~keep],0)
    require(np.isin(d["pol"],[-1,1]).all(),"question direction")
    coverage = np.bincount((stable[m,:2]!=0).sum(1),minlength=3)
    same(coverage,[1,3,14] if q else [1,6,60])
    return dict(n=n,groups=len(set(d["group"][i])),valid=int(keep.sum()),
                stable_legs_0_1_2=coverage.tolist(),unlinked=int(d["unlinked"].sum()))


def create(root,out):
    code = versions()
    prev = run(root,"181_transfer")
    receipt(prev/"panel",PHOTO,photo())
    require(receipt(prev/"apply",APPLY,applied())["parent"]==PHOTO,"pose ancestry")
    info = receipt(prev/"blind",BLIND,old_code())
    require(info["panel"]==PHOTO and info["gpu"]==APPLY,"historical ancestry")
    x = np.load(prev/"panel/features.npy",allow_pickle=False)
    g,stable = geometry(root)
    same(g["q"],np.repeat([0,1],[67,18]))
    require(x.shape==(85,16) and np.isfinite(x).all() and np.isin(stable,[-1,0,1]).all(),"values")
    summary = {}
    for q,tag in enumerate(TAGS):
        d = array(prev/"panel"/(tag+".npz"))
        summary[tag] = align(d,g,stable,q,x[g["q"]==q])
    mean,scale,w,offset,beta = parameters(root)
    out.mkdir()
    np.savez(out/"features.npz",x=x,s=stable[:,:2])
    np.savez(out/"weights.npz",mean=mean,scale=scale,w=w,offset=offset,beta=beta)
    dump(out/"support.json",summary)
    dump(out/"seal.json",dict(code=code,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(summary)
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    create(**vars(p.parse_args()))
