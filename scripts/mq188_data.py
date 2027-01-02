"""Build the full training projection roster and validate earlier frame positions.

python -B scripts/mq188_data.py RUNS RAW NEW_PANEL
Only planar positions and roster identifiers enter acquisition. No depth labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mq187_data import (load_data, loaded, prepare, same, receipt, run, train, TRAIN, INPUT,
                        CAM, SIZE, array, project, digest, require, versions as prev)
from mq186_video import split
from mq188_fetch import write

PLAN = Path(__file__).resolve().parents[1]/"reports/mq188_stream/protocol.md"
PIN = "e23c789a2a82fb320054b060346dd0f3a7a875a157f1c60dfcface24e238e105"
OLD = (("186_video","931816814c708e33a7e2257602518851d2c8daa99db9233070759d8439328a9d",
        "18cdcacb30e7398129a889b81f60ccdaa5c8ab4658a5d16c5698785fe41d2b34"),
       ("187_clips","9cba18728f210b503cc5f1be6e4e211b83212e7477fe273bd90807f12691567e","4b5116c713c44a13a210a6fd08672a4910b174bb3981d92497b83616bc8faa24"))
PILOT = (*range(9),30,31)
ALL = tuple(range(390))


def sources(*names):
    return [digest(Path(__file__).with_name("mq"+k+".py")) for k in names]


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return prev()+[PIN]+sources("188_fetch","188_data")


def prior(root,k):
    import mq186_data
    name,pin,_ = OLD[k]
    old = run(root,name)
    r = receipt(old/"panel",pin,prev() if k else mq186_data.versions())
    require(digest(old/"video.json")==r["video"],"video")
    return old


def panel(root,raw,out):
    ver = versions()
    people,clips = split(raw)
    a = load_data(run(root,"81_views")/"data")
    b = loaded(run(root,"172_axis")/"input",INPUT)
    for k in ("K","E","clip","frame","subject"):
        same(a[k],b[k])
    counts,chosen = [],[]
    for i in ALL:
        ids = np.flatnonzero(a["clip"]==i)
        same(a["frame"][ids],np.arange(len(ids)))
        same(a["subject"][ids],people.index(clips[i][0]))
        counts.append(len(ids))
        chosen.extend(ids[::50])
    ix = np.asarray(chosen)
    same(ix,np.flatnonzero(a["frame"]%50==0))
    require(sum(counts)==81097 and len(ix)==1814,"full panel")
    same(a["x"][ix,:2],b["x"][ix,:2])
    who = a["subject"][ix]
    same(np.unique(who),np.arange(13))
    require(a["ok"][ix].all() and b["ok"][ix].all(),"reference joints")
    xyz = np.concatenate([b["x"][ix,6:8],b["x"][ix,4:6],a["x"][ix,2:4],a["x"][ix,:2]],1)
    uv = np.empty((len(ix),2,8,2),float)
    for j in range(13):
        uv[who==j] = project(xyz[who==j],a["K"][j,list(CAM)],a["E"][j,list(CAM)])
    require(((uv>=0)&(uv<SIZE)).all(),"image bounds")
    x,valid,_,_ = prepare(uv,np.ones(uv.shape[:-1],bool))
    require(valid.all(),"degenerate torso")
    fit = run(root,"184_noise")/"panel"
    receipt(fit,TRAIN,train())
    with np.load(fit/"train.npz",allow_pickle=False) as f:
        same(f["subject"][ix],who)
        ref = f["x"][ix][:,CAM]
    np.testing.assert_allclose(x,ref,atol=1e-11,rtol=0)
    points = dict(uv=uv.reshape(-1,8,2),x=x.reshape(-1,16),rows=ix,
                  clip=a["clip"][ix],subject=who,frame=a["frame"][ix],counts=np.asarray(counts))
    for k in range(2):
        record = array(prior(root,k)/"panel/points.npz")
        m = np.isin(points["clip"],range(1,9) if k else [0])
        for key in ("uv","x"):
            np.testing.assert_allclose(points[key][m.repeat(2)],record[key],atol=1e-11,rtol=0)
        if k:
            same(record["rows"],ix[m])
    test = np.isin(points["clip"],[30,31])
    same(who[test],1)
    support = dict(clips=len(counts),times=len(ix),images=len(points["x"]),pilot_new=int(test.sum()),
                   pilot_counts=counts[30:32],per_person=np.bincount(who).tolist(),aligned_old=60,
                   outside=0,normalized_gap=float(abs(ref-x).max()))
    out.mkdir()
    np.savez(out/"points.npz",**points)
    write(out/"support.json",support)
    write(out/"seal.json",dict(code=ver,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(support)
    print("panel",digest(out/"seal.json"))


def read_panel(path,pin):
    receipt(path,pin,versions())
    return array(path/"points.npz")


def indices(data,i):
    require(i in ALL,"ordinal")
    m = data["clip"]==i
    n = int(data["counts"][i])
    same(data["frame"][m],np.arange(0,n,50))
    same(data["subject"][m],i//30)
    return n,m.repeat(2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","raw","out"):
        p.add_argument(k,type=Path)
    panel(**vars(p.parse_args()))
