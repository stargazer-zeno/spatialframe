"""Assemble MQ184 sensor experiments from sealed train-only geometry.

python -B scripts/mq184_data.py MQ81_DATA MQ180 MQ182 NEW_PANEL
Write predictor inputs and frozen parameters separately from evaluation masks.
"""
import argparse
from pathlib import Path
import numpy as np
from mq81_views import load_data
from mq180_data import receipt, sign, digest, dump, same, require
from mq180_check import load
from mq180_stats import selections
from mq182_data import TRAIN, FIT, versions as prev, read, offset
from mq182_worlds import code as previous

PLAN = Path(__file__).resolve().parents[1]/"reports/mq184_noise/protocol.md"
PIN = "a01247d7fda3dd78848a2af68e19cb29d64a8ce443007ef8dfb80573041e93e9"
GEOM = "beec563acff50f6a16f6c557479c8f4ab99cf5f9358578a0a4fcaedadea225a5"
WORLDS = "8da4cceb50bb08c90825d796aac35bcd700220ee85e7d012bca1947c4ca1b8a5"


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,GEOM,WORLDS,digest(Path(__file__))]


def local(a):
    """Ankle minus knee in optical depth, in anatomical order."""
    R = a["E"][a["subject"]][:,:,2,:3]
    diff = a["x"][:,:2]-a["x"][:,2:]
    return sign(np.einsum("nvc,nsc->nvs",R,diff))


def image(x):
    """Torso normalization preserves vertical order."""
    p = x.reshape(*x.shape[:-1],8,2)
    return sign(p[...,6:8,1]-p[...,4:6,1],1e-12)


def validate_donor(idx,clip,who):
    require(len(idx)==len(who)==len(clip) and np.issubdtype(idx.dtype,np.integer),"shape")
    same(np.sort(idx),np.arange(len(idx)))
    same(clip[idx],clip)
    same(who[idx],who)
    require(not (idx==np.arange(len(idx))).any(),"same frame")
    same(idx,offset(clip))


def create(knees,old,geom,out):
    code = versions()
    receipt(geom/"panel",GEOM,prev())
    require(receipt(geom/"worlds",WORLDS,previous())["parent"]==GEOM,"reference")
    require(digest(old/"panel/seal.json")==TRAIN,"training")
    train,aux,f = load(old/"panel",old/"fit",FIT)
    raw = load_data(knees)
    ctx = read(geom/"panel/context.npz")
    measured = read(geom/"worlds/trace.npz")["local"]
    for key in ("clip","frame","subject"):
        same(raw[key],ctx[key])
        same(ctx[key],train[key] if key=="subject" else aux[key])
    ids,x = train["subject"],train["features"]
    require(train["complete"].all() and train["good"].all() and raw["ok"].all(),"support")
    signs = local(raw)
    same(signs[:,[0,2]],sign(measured[:,:,0]))
    same(train["targets"][:,[0,2]],ctx["target"])
    validate_donor(ctx["donor"],aux["clip"],ids)
    require(signs.shape==(81097,3,2) and (signs!=0).all(),"sign source")
    param = dict(mean=f["mean"],scale=f["scale"],weights=f["weights"][:,:,2,:],
                 bias=f["offset"],x=x,subject=ids,s=signs,y=image(x),
                 delayed=signs[ctx["donor"]],camera=train["targets"][...,0])
    groups = {name:mask for name,_,mask in selections(train,aux)}
    for key in ("LR_reverse","LR_same","all","sparse_reverse","sparse_same"):
        same(groups[key],ctx[key])
    same(sign(f["pred"][:,[0,2],2]),ctx["pred"])
    evaluation = dict(target=train["targets"],held=f["pred"][:,:,2],frame=aux["frame"],
                      clip=aux["clip"],donor=ctx["donor"],**groups)
    summary = dict(views=int(len(x)*3),frames=len(x),subjects=len(set(ids)),
                   clips=len(set(aux["clip"])),missing_depth_bits=int((signs==0).sum()),
                   missing_image_bits=int((param["y"]==0).sum()),changed_by_delay=int(
                       (signs!=param["delayed"]).sum()),counts={k:int(m.sum()) for k,m in groups.items()})
    out.mkdir()
    np.savez(out/"train.npz",**param)
    np.savez(out/"eval.npz",**evaluation)
    dump(out/"support.json",summary)
    dump(out/"seal.json",dict(code=code,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(summary)
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("knees","old","geom","out"):
        parser.add_argument(k,type=Path)
    create(**vars(parser.parse_args()))
