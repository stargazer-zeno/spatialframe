"""Rebuild the two MQ181 training panels without answers or new model calls.

python -B scripts/mq181_data.py RUNS NEW_PANEL
Save normalized points separately from model votes and old geometric decisions.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq77_inputs import seal, load
from mq77_policy import require
from mq150_data import same, run, array
from mq173_roster import CAP, find, panel
from mq173_readout import frozen, restore
from mq173_capture import SPLIT
from mq173_geometry import rankings, decide, observe, signed
from mq174_roster import panel as boxed
from mq174_readout import frozen as crop
from mq174_capture import SPLIT as BOX
from mq174_policy import readout, compose
from mq180_data import prepare

PLAN = Path(__file__).resolve().parents[1]/"reports/mq181_transfer/protocol.md"
PIN = "d3b7e2fba2a9302c441cbf1cc90dd632414973000835c3895dcf27cc3bd864b2"
TAGS = ("173_rgb","174_transfer")
PRIOR = ("99da84737856b79e76184d7b90414276ecd19d4e59e3b50fbf962b776ce12db3",
         "2101c2ff4dc3d48911c03c912af09758a3dddbf56c193abe9c9a7d7ac85e56f5")


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,*PRIOR,digest(Path(__file__))]


def pose8(raw,x,ix,box):
    pose = []
    for j,i in enumerate(ix):
        frame = raw[x["sha"][i]]
        same(frame["boxes"][0][2:],x["size"][j])
        p = np.asarray(frame["joints"][x["box"][i] if box else 0],float)
        require(p.shape==(133,3),"COCO133")
        pose.append(p[[5,6,11,12,13,14,15,16]])
    points = np.stack(pose)
    same(points[:,:4],x["joints"])
    uv = points[...,:2]
    valid = np.isfinite(points).all(-1) & (points[...,2]>=.5)
    valid &= ((uv>=0)&(uv<x["size"][:,None,:])).all(-1)
    features,good,height,face = prepare(uv,valid)
    return uv,features,good,height,face


def ankles(z,f,points,torso):
    """Here point zero is anatomical left even if its x coordinate is larger."""
    rows = []
    for k in range(2):
        a = observe(z[k] if k==0 else z[k,:,::-1],f[k],points,torso)
        c,b = (0 if a[key] is None else signed(a[key]) for key in ("camera","body"))
        rows.append([c,c*a["image"],b])
    return np.array(rows)


def geometric(root,which,x,main,uv,ok,h,pol):
    src = load(root/"blind/seal.json",PRIOR[which])
    tools,screen,alt = [],[],[]
    for split,indices in (BOX if which else SPLIT).items():
        meta = seal(root/split,src[split])
        require(meta["part"]==split and
                meta["env"]["input_digest"]==digest(root/"panel/requests.json"),"depth")
        for j in indices:
            require(len(alt)==j,"shard order")
            r = array(root/split/f"{j:03}.npz")
            z,f = r["depth"],r["f"]
            require(z.shape==(2,*x["size"][j,::-1]) and f.shape==(2,) and
                    np.isfinite(f).all() and (f>0).all(),"depth order")
            xy,t = x["xy"][j],x["joints"][j]
            if which:
                v,a = readout(z,f,xy,t,x["category"][main[j]],h[j],pol[j])
            else:
                v = rankings(z,f,xy,t,x["old"][j])
                a = decide(np.array([s["screen"] for s in v]),h[j],pol[j])
            tools.append(a)
            screen.append([s["screen"] for s in v])
            alt.append(ankles(z,f,uv[j,-2:],t) if ok[j] else np.zeros((2,3),int))
    tools = np.stack(tools)
    same(screen,x["screen"])
    same(tools,x["tools"])
    same(compose(x["votes"],main,tools) if which else restore(tools,x),x["answer"])
    same(x["answer"][:,0],x["votes"])
    center = tools[:,[1,2,3] if which else [2,3,5]]
    low = np.sign(x["xy"][:,1,1]-x["xy"][:,0,1]).astype(int)*h*pol
    sides = np.stack(alt)
    ankle = np.where(sides[:,0]==sides[:,1],sides[:,0],0)*pol[:,None]
    return np.column_stack((low,center,ankle)),sides


def data(root,raw,which):
    base = run(root,TAGS[which])
    meta = load(base/"blind/seal.json",PRIOR[which])
    orig = (boxed if which else panel)(base/"panel",meta["panel"])
    x = (crop if which else frozen)(base/"blind",PRIOR[which])
    for k,v in orig.items():
        same(x[k],v)
    main = x["main"] if which else np.arange(67)
    require(len(main)==len(set(main))==(18 if which else 67) and
            len(set(x["group"][main]))==(13 if which else 54),"scope")
    h = x["mapping"][main] if which else x["h"]
    pol = x["pol"][main]
    require((abs(h)==1).all() and (abs(pol)==1).all(),"polarity")
    uv,features,ok,height,face = pose8(raw,x,main,which)
    geo,sides = geometric(base,which,x,main,uv,ok,h,pol)
    private = {k:x[k] for k in ("ids","sha","group","part","category","votes","answer","tools")}
    unlinked = ~x["shared"][main] if which else np.ones(len(main),bool)
    if which:
        require(unlinked.sum()==8,"linkage")
        same(geo[:,0],x["tools"][:,0])
    private.update(uv=uv,main=main,ok=ok,height=height,face=face,h=h,pol=pol,
                   geo=geo,sides=sides,unlinked=unlinked)
    return private,features


def create(root,out):
    code = versions()
    lower,_ = find(root.glob("*_mq33_full/data"),CAP)
    raw = {r["sha"]:r for r in read(lower/"raw.jsonl")}
    pairs = [data(root,raw,q) for q in (0,1)]
    out.mkdir()
    summary = {}
    for tag,(d,_) in zip(TAGS,pairs,strict=True):
        np.savez(out/(tag+".npz"),**d)
        summary[tag] = dict(eligible=len(d["main"]),valid=int(d["ok"].sum()),
                            groups=len(set(d["group"][d["main"]])),replayed=int(d["answer"].size))
    features = np.vstack([f for _,f in pairs])
    require(features.shape==(85,16) and np.isfinite(features).all(),"model input")
    np.save(out/"features.npy",features,allow_pickle=False)
    dump(out/"support.json",summary)
    dump(out/"seal.json",dict(code=code,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(summary)
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    create(**vars(p.parse_args()))
