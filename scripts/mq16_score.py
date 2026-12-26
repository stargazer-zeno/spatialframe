"""Report out-of-fold MQ16 answers and exact-text contrast pairs.

Usage: python -B scripts/mq16_score.py RUN FIT NEW.json. Reads only sealed
training diagnostics. Publishes counts and uncertainty, never IDs or features.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

from mq8_data import digest,dump
from mq16_features import MODES,SEED
from mq16_fit import verify, load, code, require, DEPTHS, FAMILIES, REVISIONS

DRAWS=10000
BASES=("native","swap","ensemble","word","lower","capital","majority","last_word",
       "last","pen_Y","pen_P","pen_XY","pen_roll")


def pairs(rows,y):
    pool=defaultdict(lambda:([],[]))
    for i,r in enumerate(rows):
        pool[(r["question"],tuple(r["options"]))][int(y[i]>0)].append(i)
    return np.array([p for a,b in pool.values() for p in zip(a,b)],dtype=int).reshape(-1,2)


def arm(p,y,matched):
    ok=p==y
    left=y<0
    l,r=matched.T
    return dict(n=len(p),correct=int(ok.sum()),unresolved=int((p==0).sum()),
                correct_left=int(ok[left].sum()),correct_right=int(ok[~left].sum()),
                left=int(left.sum()),right=int((~left).sum()),accuracy=float(ok.mean()),
                balanced=float((ok[left].mean()+ok[~left].mean())/2) if left.any() and (~left).any() else None,
                pairs=len(l),both=int((ok[l]&ok[r]).sum()),
                both_wrong=int(((p[l]>0)&(p[r]<0)).sum()),
                same=int(((p[l]==p[r])&(p[l]!=0)).sum()))


class Cluster:
    """Cluster resampling with row-weighted totals, preserving varying cluster sizes."""
    def __init__(self,questions):
        _,self.idx,self.sizes=np.unique(questions,return_inverse=True,return_counts=True)
        n=len(self.sizes)
        self.w=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=DRAWS).astype(float)
        self.ns=self.w@self.sizes

    def diff(self,a,b):
        d=a.astype(float)-b
        effects=self.w@np.bincount(self.idx,weights=d)/self.ns
        return dict(delta_pp=100*float(d.mean()),ci_pp=np.percentile(effects*100,[2.5,97.5]).tolist(),
                    gains=int((a&~b).sum()),losses=int((b&~a).sum()))


def paired_report(margins,y,rows,idx):
    match=pairs(rows,y)
    q=np.array([r["question"] for r in rows])
    part=np.array([r["part"] for r in idx])
    pred={k:np.sign(m) for k,m in margins.items()}
    hit={k:p==y for k,p in pred.items()}
    for a,b in match:
        require(part[a]==part[b] and idx[a]["fold"]==idx[b]["fold"],"mixed pair")
    stats={k:arm(p,y,match) for k,p in pred.items()}
    by_part={}
    for k in FAMILIES:
        ix=np.flatnonzero(part==k)
        if len(ix):
            z=pairs([rows[i] for i in ix],y[ix])
            by_part[k]={a:arm(p[ix],y[ix],z) for a,p in pred.items()}
    matched=Cluster(q[match[:,0]])
    all_rows=Cluster(q)
    def contrasts(a,b):
        d=all_rows.diff(hit[a],hit[b])
        d["both"]=matched.diff(hit[a][match].all(axis=1),hit[b][match].all(axis=1))
        return d
    compare={k:contrasts("pen_X",k) for k in BASES}
    visual={k:contrasts(k,k+"_text") for k in DEPTHS}
    loss={k:contrasts(k,k+"_noimg") for k in DEPTHS}
    depth={k:contrasts(k,"last") for k in DEPTHS[:-1]}
    direct={k:contrasts(k,"native") for k in ("word","ensemble","last","text")}
    primary=compare["last"]
    method=(primary["delta_pp"]>=3 and primary["ci_pp"][0]>0
            and primary["both"]["delta_pp"]>=0 and
            all(r["delta_pp"]>=0 for r in compare.values()))
    gate=dict(visual=visual["last"]["ci_pp"][0]>0,method=method)
    return dict(gate=gate,arms=stats,by_part=by_part,candidate_vs=compare,visual_vs_text=visual,
                removed_image=loss,depth_vs_last=depth,vs_native=direct,
                templates=len(all_rows.sizes),pair_templates=len(matched.sizes))


def score(run,out):
    rows,idx,y,folds,archives,meta=verify(run)
    seal=load(out/"seal.json")
    require(seal["code"]==code("fit") and seal["seed"]==SEED and
            seal["inputs"]==digest(run/"plan"/"seal.json") and seal["assets"]==meta and
            seal["sources"]=={m:digest(run/m/"seal.json") for m in REVISIONS},"fit version")
    require(set(seal["files"])=={m+"."+tag+".npz" for m in REVISIONS for tag in ("weights","margins")},
            "missing fit files")
    require(all(digest(out/p)==h for p,h in seal["files"].items()),"fit hash")
    results={}
    for m,(_,z,cfg,info,costs) in archives.items():
        with np.load(out/(m+".margins.npz"),allow_pickle=False) as d:
            margins=dict(d)
        require(all(v.shape==y.shape and np.isfinite(v).all() for v in margins.values()),"invalid margin")
        result=paired_report(margins,y,rows,idx)
        require(result["arms"]["native"]["pairs"]==175,"pairing drift")
        native=z[0,:,1]-z[0,:,0]
        result["responses"]={k:dict(n=len(y),changed=int((np.sign(native)!=np.sign(z[j,:,1]-z[j,:,0])).sum()))
                             for j,k in enumerate(MODES) if k in ("h","v","r")}
        result.update(environment={k:v for k,v in cfg.items() if k not in ("host","pid")},
                      features=info,costs=costs)
        results[m]=result
    return dict(models=results,seed=SEED,draws=DRAWS,fit=seal,score_code=code("score"),
                selection_code=code("data"),n=len(rows),parts=dict(Counter(x["part"] for x in idx)),
                sources=len({x["group"] for x in idx}),image_hashes=len({x["sha"] for x in rows}),
                folds=np.bincount(folds).tolist(),
                visual=all(r["gate"]["visual"] for r in results.values()),
                method=all(r["gate"]["method"] for r in results.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","fit","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=score(args.run,args.fit)
    dump(args.out,result)
    print(args.out,"MirrorQA training only",result["n"],"sources",result["sources"],
          "visual",result["visual"],"method",result["method"])
    for m,v in result["models"].items():
        print(m,{k:r["correct"] for k,r in v["arms"].items()},v["gate"])
