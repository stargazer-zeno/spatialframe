"""Assemble MQ182 geometry and freeze earlier held-out decisions separately.

python -B scripts/mq182_data.py MQ81_DATA MQ172 MQ180 NEW_PANEL
Checks split, joints, alignment, predictions and timing controls without images.
"""
import argparse
from pathlib import Path
import numpy as np
from mq180_data import require, source, project, receipt, sign, digest, dump, same
from mq180_check import load
from mq180_stats import version, selections

PLAN = Path(__file__).resolve().parents[1]/"reports/mq182_ambiguity/protocol.md"
PIN = "f309a18837890b8f4d5e0cccb803a9814a770035447ad91a6500b2ca29e9fe5d"
FIT = "4afaf406a20594460bae87074adb80361143efb86baaf47fb7b1b66522595f40"
TRAIN = "b69833662eb8d31cbe63789c099ca2e0fb2c82a43732c9f1c02f5c6b80c43907"
SIZES = dict(LR_reverse=17647,LR_same=20125,sparse_reverse=377,sparse_same=461,all=81097)


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return version()+[PIN,FIT,TRAIN,digest(Path(__file__))]


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def offset(clip):
    """Same displaced frame for both cameras. Preserve the per-clip multiset."""
    require(clip.ndim==1 and (np.diff(clip)>=0).all(),"clip order")
    _,start,count = np.unique(clip,return_index=True,return_counts=True)
    require(count.min()>=3,"short clip")
    i = np.arange(len(clip))
    lo,n = np.repeat(start,count),np.repeat(count,count)
    donor = lo+(i-lo+n//3)%n
    same(clip[donor],clip)
    same(np.sort(donor),i)
    require((donor!=i).all(),"fixed point")
    return donor


def raw(knees,torso,old):
    d,a,z = source(knees,torso)
    f,aux,support = project(d,a,z)
    require(digest(old/"panel/seal.json")==TRAIN,"training identity")
    prior,meta,held = load(old/"panel",old/"fit",FIT)
    for tag in ("subject","complete","good","features","targets"):
        same(f[tag],prior[tag])
    for tag in ("valid","frame","clip","outside"):
        same(aux[tag],meta[tag])
    ids = d["subject"]
    e,k = d["E"][ids][:,[0,2]],d["K"][ids][:,[0,2]]
    # Ankles, pelvis, neck, hips and knees. Both bilateral pairs start on the left.
    x = np.concatenate([d["x"][:,:6],a["x"][:,2:4]],axis=1)
    xyz = x[:,None]@e[...,:3].swapaxes(-1,-2)+e[...,3][:,:,None,:]
    require((xyz[...,2]>0).all() and np.isfinite(xyz).all() and xyz.dtype==np.float64,
            "camera geometry")
    groups = {key:m for key,p,m in selections(f,aux) if key in SIZES and p==(0,2)}
    same(sorted(groups),sorted(SIZES))
    require(all(v.sum()==SIZES[key] for key,v in groups.items()),"paired denominators")
    target = f["targets"][:,[0,2]]
    pred = sign(held["pred"][:,[0,2],2])
    reverse = groups["LR_reverse"]
    require(((pred[reverse]==sign(target[reverse])).all((1,2))).sum()==5518,"held-out baseline")
    context = dict(subject=ids,clip=aux["clip"],frame=aux["frame"],target=target,
                   pred=pred,donor=offset(aux["clip"]),**groups)
    return dict(xyz=xyz,K=k),context,dict(source=support,counts=SIZES,
            geometry_views=int(xyz.shape[0]*2),held_predictions=int(pred.size))


def create(knees,torso,old,out):
    code = versions()
    geom,aux,stats = raw(knees,torso,old)
    out.mkdir()
    np.savez(out/"geometry.npz",**geom)
    np.savez(out/"context.npz",**aux)
    dump(out/"support.json",stats)
    dump(out/"seal.json",dict(code=code,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats["counts"])
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("knees","torso","old","out"):
        p.add_argument(key,type=Path)
    create(**vars(p.parse_args()))
