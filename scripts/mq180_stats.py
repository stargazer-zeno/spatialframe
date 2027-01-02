"""Paired endpoint analysis for MQ180. All comparisons use fixed held-out scores.

python -B scripts/mq180_stats.py PANEL FIT FIT_PIN NEW_DIR
Only aggregates are public. Save decisions per camera in the private run.
"""
import argparse
import itertools
from pathlib import Path
import json
import numpy as np
from mq180_data import require, sign, same, digest, dump
from mq180_fit import MODELS, SEED, code
from mq180_check import load

METHODS = ("H","F")+MODELS+("O",)
REPS = 10000


def version():
    return code()+[digest(Path(__file__)),digest(Path(__file__).with_name("mq180_check.py"))]


def votes(d,aux,raw):
    v = sign(raw)
    c = v[:,:,1,0]
    truth = sign(d["targets"])
    h = aux["height"]
    signals = {"H":np.stack((h,h),-1),"F":np.stack((c,c*aux["facing"]),-1)}
    signals.update({name:v[:,:,j] for j,name in enumerate(MODELS)})
    signals["O"] = np.stack((truth[:,:,0],truth[:,:,0]*aux["oracle"]),-1)
    for k in ("B","Shift"):
        same(signals[k][:,:,0],signals["Q"][:,:,0])
    same(signals["B"][:,:,1],signals["Both"][:,:,1])
    return truth,signals


def selections(d,a):
    c,b = d["targets"].transpose(2,0,1)
    strong = a["valid"] & (abs(c)>=100) & (abs(b)>=100)
    for label,pair in (("LR",(0,2)),("LM",(0,1)),("MR",(1,2))):
        usable = a["valid"][:,pair].all(1)
        keep = strong[:,pair].all(1)
        change = c[:,pair[0]]*c[:,pair[1]]<0
        for kind,mask in (("reverse",change),("same",~change)):
            yield label+"_"+kind,pair,keep&mask
            if label=="LR":
                yield "sparse_"+kind,pair,keep&mask&(a["frame"]%50==0)
                yield "any_"+kind,pair,usable&mask
        if label=="LR":
            yield "strong",pair,keep
            yield "all",pair,usable


def endpoints(p,ref):
    require(p.shape==ref.shape==(len(ref),2,2) and np.isin(p,[-1,0,1]).all() and
            np.isin(ref,[-1,1]).all() and (ref[:,0,1]==ref[:,1,1]).all(),"paired reference")
    ok = p==ref
    both = ok.all(1)
    joint = both.all(1)
    stats = dict(joint=int(joint.sum()),endpoint=ok.sum(0).tolist(),both=both.sum(0).tolist(),
                 both_wrong=(p==-ref).all(1).sum(0).tolist(),
                 relation=(p[:,0]*p[:,1]==ref[:,0]*ref[:,1]).sum(0).tolist(),
                 unresolved=int((p==0).any((1,2)).sum()))
    return joint,both,stats


def paired(delta,ids):
    require(delta.shape==ids.shape and np.isin(delta,[-1,0,1]).all(),"individual effects")
    subjects,counts = np.unique(ids,return_counts=True)
    totals = np.array([int(delta[ids==s].sum()) for s in subjects])
    return counts,totals,100*totals/counts


def uncertainty(pp):
    n = len(pp)
    require(1<n<=13 and np.isfinite(pp).all(),"support")
    signs = np.asarray(list(itertools.product((-1,1),repeat=n)))
    p = float(np.mean(abs(signs@pp)>=abs(pp.sum())-1e-10))
    rng = np.random.default_rng(SEED)
    bootstrap = pp[rng.integers(n,size=(REPS,n))].mean(1)
    leave = (pp.sum()-pp)/(n-1)
    return dict(p=p,patterns=len(signs),interval_pp=np.percentile(bootstrap,[2.5,97.5]).tolist(),
                leave_pp=[float(leave.min()),float(leave.max())])


def summary(ref,pred,ids,clips,orient,primary):
    q,bq,_ = endpoints(pred["Q"],ref)
    out,all_hits = {},{}
    for name,p in pred.items():
        h,b,z = endpoints(p,ref)
        delta = h.astype(int)-q.astype(int)
        size,net,pp = paired(delta,ids)
        _,_,macro = paired(h.astype(int),ids)
        z.update(macro_pct=float(macro.mean()),delta_pp=float(pp.mean()),net=int(delta.sum()),
                 fixed=int(sum(delta>0)),harmed=int(sum(delta<0)),
                 people=[int(sum(pp>0)),int(sum(pp==0)),int(sum(pp<0))])
        if name=="B":
            same(p[:,:,0],pred["Q"][:,:,0])
            db = b[:,1].astype(int)-bq[:,1].astype(int)
            same(delta,db*bq[:,0])
            z["B_net_by_C"] = [int(sum(db[bq[:,0]])),int(sum(db[~bq[:,0]]))]
            if primary:
                z["test"] = uncertainty(pp)
        out[name] = z
        all_hits[name] = h
    details = []
    for sub in sorted(set(ids)):
        use = ids==sub
        counts = {k:int(v[use].sum()) for k,v in all_hits.items()}
        details.append(dict(n=int(use.sum()),by_method=counts,
                            delta=int(counts["B"]-counts["Q"])))
    potential = (orient==ref[:,:,0]*ref[:,:,1]).all(1)
    same((all_hits["F"] & ~potential).sum(),0)
    return dict(n=len(ref),people=len(size),clips=len(set(clips)),methods=out,
                F_upper=int(potential.sum()),subjects=details)


def evaluate(d,a,fit):
    ref,signals = votes(d,a,fit["pred"])
    groups = {}
    for name,pair,keep in selections(d,a):
        take = lambda x: x[keep][:,pair]
        groups[name] = summary(take(ref),{k:take(v) for k,v in signals.items()},d["subject"][keep],
                               a["clip"][keep],take(a["facing"]),name=="LR_reverse")
    same([groups[k]["n"] for k in ("LR_reverse","LR_same","LM_reverse","LM_same",
          "MR_reverse","MR_same","strong","all","sparse_reverse","sparse_same")],
         [17647,20125,4452,30885,3778,32535,37772,81097,377,461])
    same(groups["strong"]["methods"]["O"]["joint"],25495)
    same(groups["strong"]["methods"]["O"]["unresolved"],53)
    for k in METHODS:
        same(groups["strong"]["methods"][k]["joint"],
             sum(groups["LR_"+t]["methods"][k]["joint"] for t in ("reverse","same")))
    result = dict(primary="LR_reverse",comparison="B minus Q, joint macro",seed=SEED,
                  resamples=REPS,axes=["C","B"],methods=METHODS,scopes=groups)
    return result,signals


def score(panel,run,pin,out):
    d,a,fit = load(panel,run,pin)
    result,signals = evaluate(d,a,fit)
    out.mkdir()
    np.savez_compressed(out/"decisions.npz",**{k:v.astype(np.int8) for k,v in signals.items()})
    with (out/"results.json").open("x") as f:
        print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False),file=f)
    dump(out/"seal.json",dict(code=version(),parent=pin,
        files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("aggregate",out.resolve()/"results.json")
    for key,row in result["scopes"].items():
        t = row["methods"]
        print(key,row["n"],"Q B Shift Both",*[t[k]["joint"] for k in ("Q","B","Shift","Both")],
              "net",t["B"]["net"],"macro pp",round(t["B"]["delta_pp"],4))
    print("primary",result["scopes"]["LR_reverse"]["methods"]["B"])
    print("score seal",digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("panel","run","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
