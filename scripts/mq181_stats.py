"""MQ181 historical hit replay and paired changes, called after blind sealing.

python -B scripts/mq181_stats.py RUNS RUN BLIND_PIN NEW_DIR
Inputs are old binary hit masks and signed actions. No answer files are read.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import seal
from mq77_policy import require
from mq150_data import array, same, run
from mq173_geometry import METHODS as FULL
from mq174_policy import METHODS as BOX
from mq177_stats import grouped
from mq180_data import receipt
from mq181_data import TAGS, PRIOR, versions
from mq181_check import METHODS, code

SCORES = ("cc4c9b7a30401f414ca209213bfb79d775c255afd211c59a732d50a18f415a2f",
          "e8f648d294dd7c2115e4c8fff62bfff4cc3d808ae1d67ea5e03f36a65e76b20c")


def replay(old,hit,new):
    """Use one answered anchor on each affected row, validating every other cell."""
    require(old.shape==hit.shape and hit.dtype==bool and len(old)==len(new)
            and np.isin(old,[-1,0,1]).all() and np.isin(new,[-1,0,1]).all(),"vote domain")
    vote = old.reshape(len(old),-1)
    require((vote!=0).any(1).all(),"unanswered row")
    j = np.argmax(vote!=0,axis=1)
    a = vote[np.arange(len(old)),j,None,None]
    ok = hit.reshape(len(hit),-1)[np.arange(len(hit)),j,None,None]
    def measure(x):
        return (x!=0)&((x==a)==ok)
    same(measure(old),hit)
    return measure(new)


def historical(root,q,d,act):
    parent = run(root,TAGS[q])
    scored = parent/"scored"
    meta = seal(scored,SCORES[q])
    require(meta["blind"]==PRIOR[q],"previous predictions")
    for k,name in (("code","score"),("stats","stats")):
        require(meta[k]==digest(Path(__file__).with_name(f"mq{173+q}_{name}.py")),"score code")
    ix = d["main"]
    old = d["answer"]
    keep = np.ones(len(old),bool)
    keep[ix] = False
    same(act["ids"],d["ids"])
    same(act["sha"],d["sha"])
    if q:
        hist = np.load(scored/"hits.npy",allow_pickle=False)
        same(hist[ix,0].sum(0),[14]*3)
        same(act["answer"][keep],np.repeat(old[keep,:1],len(METHODS),axis=1))
        same(hist[keep],np.repeat(hist[keep,:1],len(BOX),axis=1))
        same(old[keep],np.repeat(old[keep,:1],len(BOX),axis=1))
    else:
        prior = array(scored/"hits.npz")
        hist = prior["hit"]
        same(hist[:,0].sum(0),[53,53,52])
        same(hist[:,5].sum(0),[54,54,56])
        x = array(parent/"blind/predictions.npz")
        for k in ("direct","fallback"):
            same(replay(old,hist,x[k][:,None,:])[:,0],prior[k])
    same(old.shape,hist.shape)
    hits = np.repeat(hist[:,:1],len(METHODS),axis=1)
    hits[ix] = replay(old[ix],hist[ix],act["answer"][ix])
    return hist,hits,meta["ref"]


def changes(a,b):
    return dict(gain=(a&~b).sum(0).tolist(),loss=(b&~a).sum(0).tolist())


def subset(d,a,hist,hits,which,rows):
    ix = d["main"][rows]
    before,after = hist[ix],hits[ix]
    q = after[:,METHODS.index("Q")]
    base = before[:,0]
    b = after[:,METHODS.index("B")]
    stats = {}
    for j,key in enumerate(METHODS):
        mask = a["tools"][rows,j]!=0
        res = after[:,j]
        same(res[~mask],base[~mask])
        same(res[mask],np.repeat(res[mask,:1],3,axis=1))
        stats[key] = dict(correct=res.sum(0).tolist(),direct=int(mask.sum()),
                          direct_correct=int(res[mask,0].sum()),vs_full=changes(res,base),
                          vs_q=changes(res,q),vs_b=changes(res,b))
    legacy = {}
    for j,key in enumerate(BOX if which else FULL):
        direct = d["tools"][rows,j]!=0
        legacy[key] = dict(correct=before[:,j].sum(0).tolist(),direct=int(direct.sum()),
                           direct_correct=int(before[direct,j,0].sum()))
    return dict(n=len(ix),groups=len(set(d["group"][ix])),legacy=legacy,methods=stats)


def sections(d,q):
    ix = d["main"]
    idx = np.arange(len(ix))
    yield "eligible",idx
    for key in ("category","part"):
        v = d[key][ix]
        for val in np.unique(v):
            yield key+"_"+str(val),idx[v==val]
    if q:
        yield "unlinked",idx[d["unlinked"]]


def evaluate(root,folder,pin,out):
    meta = receipt(folder/"blind",pin,code())
    receipt(folder/"panel",meta["panel"],versions())
    result,refs,masks = {},[],{}
    for q,tag in enumerate(TAGS):
        d,a = [array(folder/k/(tag+".npz")) for k in ("panel","blind")]
        hist,hits,ref = historical(root,q,d,a)
        refs.append(ref)
        masks[tag] = hits
        summary = {k:subset(d,a,hist,hits,q,r) for k,r in sections(d,q)}
        ix = d["main"]
        delta = hits[ix,2,0].astype(int)-hits[ix,1,0].astype(int)
        result[tag] = dict(sections=summary,paired=grouped(delta,d["group"][ix]),
            all_rows=dict(n=len(hits),Full=hist[:,0].sum(0).tolist(),
                          **dict(zip(METHODS,hits.sum(0).tolist(),strict=True))))
        print(tag,result[tag]["paired"])
        print("first column",{k:v["correct"][0] for k,v in summary["eligible"]["methods"].items()})
    require(len(set(refs))==1,"reference mismatch")
    out.mkdir()
    np.savez(out/"hits.npz",**masks)
    dump(out/"results.json",result)
    dump(out/"seal.json",dict(blind=pin,scored=SCORES,code=digest(Path(__file__)),
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    evaluate(**vars(p.parse_args()))
