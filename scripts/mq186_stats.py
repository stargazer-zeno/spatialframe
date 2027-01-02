"""Measure local sign errors and paired camera effects on a locked video pilot.

python -B scripts/mq186_stats.py RUNS RUN BLIND_PIN NEW_DIR
Reference signs enter only after sealing image measurements and predictions.
"""
import argparse
import numpy as np
from pathlib import Path
from mq186_data import SAMPLE, CAM, SIZE, array, receipt, run, same, dump, digest, require, versions
from mq186_check import held, sources, sign, cpu
from mq183_data import boxes

NAMES = ("C","D","R","S","F","Y","Swap","A","OriginalD","MaskedD","OracleD","OriginalA")


def code():
    return sources()+[digest(Path(__file__))]


def quality(bits,truth):
    require(bits.shape==truth.shape and np.isin(bits,[-1,0,1]).all()
            and (abs(truth)==1).all(),"reference and prediction")
    return dict(total=int(bits.size),available=int((bits!=0).sum()),
                correct=int((bits==truth).sum()),wrong=int((bits==-truth).sum()),
                missing=int((bits==0).sum()))


def summarize(p,ref,body,mask):
    a = p[mask]
    target = ref[mask]
    present = (a!=0).all(1)
    ok = a==target[...,None]
    both = ok.all(1)
    gate = body[mask].all(1)
    def counts(z):
        return z.sum(0).tolist()
    return dict(times=len(a),body_both=int(gate.sum()),available=counts(present),
                single=counts(ok.sum(1)),both=counts(both),joint=counts(both&gate[:,None]),
                gain=counts(both&~both[:,:1]),loss=counts(~both&both[:,:1]),
                common=counts(present&present[:,:1]),
                common_C=counts(present&both[:,:1]),common_method=counts(both&present[:,:1]))


def intersect(a,b):
    return bool((np.minimum(a[1::2],b[1::2])>np.maximum(a[::2],b[::2])).all())


def overlap(pts):
    hits = []
    for xy in pts:
        t = boxes(xy[4:],np.array(SIZE))[0]
        hits.append([intersect(t[i],t[j]) for i,j in ((0,2),(1,3),(2,3),(0,1))])
    return np.asarray(hits)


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
    same(ev["clip"][ix],0)
    same(ev["frame"][ix],SAMPLE)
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
