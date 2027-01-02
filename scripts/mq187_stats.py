"""Measure local sign errors and paired camera effects on a locked video pilot.

python -B scripts/mq187_stats.py RUNS RUN BLIND_PIN NEW_DIR
Reference signs enter only after sealing image measurements and predictions.
"""
import argparse
import numpy as np
from pathlib import Path
from mq187_data import ORDER, CAM, SIZE, array, receipt, run, same, dump, digest, require, versions
from mq187_check import held, sources, sign, cpu
from mq183_data import boxes

from mq186_stats import NAMES, quality, overlap, intersect, summarize


def code():
    return sources()+[digest(Path(__file__).with_name("mq186_stats.py")),digest(Path(__file__))]


def coupled(z,stable,truth,uv):
    """Two rows per time, compare paired leg errors within each camera and overlap stratum."""
    n = len(truth)
    require(n>0 and n%2==0 and z.shape==(n,2,2,4) and stable.shape==(n,2,4) and
            truth.shape==(n,2) and uv.shape==(n,8,2) and np.isin(z,[-1,0,1]).all()
            and (abs(truth)==1).all(),"coupled inputs")
    raw,mirror = z[:,:,0],z[:,:,1]
    same(stable,np.where(raw==mirror,raw,0))
    windows = np.array([boxes(p[4:],np.asarray(SIZE))[:2] for p in uv])
    cam = np.arange(n)%2
    both = (stable[:,:,:2]!=0).all(2)
    common = both.all(1)
    out = dict(views=n,common=int(common.sum()))
    for j,name in enumerate(("main","half")):
        b,s,o = windows[:,j],stable[:,j,:2],raw[:,j,:2]
        cross = np.array([intersect(w[0],w[1]) or intersect(w[2],w[3]) for w in b])
        bad = s==-truth
        opposite = truth[:,0]!=truth[:,1]
        collapsed = s[:,0]==s[:,1]

        def table(mask):
            ix = mask&both[:,j]
            k = int(ix.sum())
            l,r = bad[ix].sum(0).tolist()
            d = int(bad[ix].all(1).sum())
            sub = ix&opposite
            m = int(sub.sum())
            c = int((sub&collapsed).sum())
            same(c,int((bad[sub].sum(1)==1).sum()))
            return dict(views=int(mask.sum()),stable=k,correct=k-l-r+d,left_only=l-d,
                        right_only=r-d,double=d,expected=l*r/k if k else None,
                        opposite=m,collapsed=c,rate=c/m if m else None)

        strata = {f"{v}_{t}":table((cam==i)&(cross==flag))
                  for i,v in enumerate(("left","right"))
                  for flag,t in enumerate(("separate","overlap"))}
        removed = (o!=0)&(s==0)
        out[name] = dict(total=table(np.ones(n,bool)),common=table(common),strata=strata,
            measured=quality(s,truth),original=quality(o,truth),
            conditional_expected=(sum(t["expected"] or 0 for t in strata.values()) if both[:,j].any() else None),
            filtered_correct=int((removed&(o==truth)).sum()),filtered_wrong=int((removed&(o==-truth)).sum()),
            original_missing=int((o==0).sum()))
    return out


def splits(pred,c,body,groups,clip):
    summary,omit = {},{}
    for i in ORDER:
        summary[str(i)] = {k:summarize(pred,c,body,m&(clip==i)) for k,m in groups.items()}
        omit[str(i)] = {}
        for k,m in groups.items():
            s = summarize(pred,c,body,m&(clip!=i))
            n = s["times"]
            delta = s["both"][1]-s["both"][0]
            same(delta,s["gain"][1]-s["loss"][1])
            omit[str(i)][k] = dict(times=n,net=delta,delta_pp=100*delta/n if n else None)
    return dict(per_clip=summary,omit_one=omit)


def score(root,folder,pin,out):
    blind = folder/"blind"
    info = receipt(blind,pin,sources())
    receipt(folder/"panel",info["panel"],versions())
    a = array(blind/"locked.npz")
    points = array(folder/"panel/points.npz")
    params = held(root,0)
    prev = run(root,"184_noise")
    ev = array(prev/"panel/eval.npz")
    ix = a["rows"]
    same(ev["clip"][ix],points["clip"])
    same(ev["frame"][ix],points["frame"])
    same(np.unique(points["clip"]),ORDER)
    with np.load(prev/"panel/train.npz",allow_pickle=False) as f:
        same(f["subject"][ix],0)
        truth = f["s"][ix][:,CAM].reshape(-1,2)
    target = sign(ev["target"][ix][:,CAM])
    require((abs(target)==1).all(),"reference")
    c = target[...,0]
    b = target[...,1]
    measured = a["bits"]
    z = a["margin"]
    oracle = cpu(points["x"],truth,params)[0,:,2]
    subset = cpu(points["x"],truth*(measured!=0),params)[0,:,2]
    pred = np.column_stack((sign(z[:,0]),sign(z[:,2:]),a["direct"],sign(a["original"]),
                            sign(subset),sign(oracle),a["raw_direct"])).reshape(-1,2,len(NAMES))
    body = sign(z[:,1]).reshape(-1,2)
    overlap_flags = overlap(points["uv"])
    channels = dict(stable=quality(measured,truth),original=quality(a["raw_bits"],truth),
          left_leg=quality(measured[:,0],truth[:,0]),right_leg=quality(measured[:,1],truth[:,1]),
          direct=quality(a["direct"],c.ravel()),raw_direct=quality(a["raw_direct"],c.ravel()),
          left_view=quality(measured[::2],truth[::2]),right_view=quality(measured[1::2],truth[1::2]))
    groups = dict(all=np.ones(len(ix),bool),reverse=ev["sparse_reverse"][ix],same=ev["sparse_same"][ix])
    report = dict(methods=NAMES,channels=channels,window_overlap=overlap_flags.sum(0).tolist(),
                  group={k:summarize(pred,c,body==b,m) for k,m in groups.items()},
                  body=quality(body,b),stable_both=int((measured!=0).all(1).sum()),
                  stable_both_correct=int((measured==truth).all(1).sum()))
    report["coupled"] = coupled(a["z"],a["windows"],truth,points["uv"])
    report.update(splits(pred,c,body==b,groups,points["clip"]))
    out.mkdir()
    np.savez(out/"trace.npz",pred=pred,c=c,b=b,body=body,truth=truth,overlap=overlap_flags)
    dump(out/"results.json",report)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(channels)
    print("groups",[(k,v["times"]) for k,v in report["group"].items()])
    for k in ("single","both","joint","loss","gain"):
        print(k,report["group"]["all"][k])
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("root",Path),("folder",Path),("pin",str),("out",Path)):
        p.add_argument(k,type=t)
    score(**vars(p.parse_args()))
