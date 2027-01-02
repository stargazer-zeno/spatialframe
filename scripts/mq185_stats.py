"""Replay binary hit masks after the MQ185 prediction lock, without answer files.

python -B scripts/mq185_stats.py RUNS RUN BLIND_PIN NEW_DIR
Score changes and common coverage per panel, retaining untouched rows.
"""
import argparse
from pathlib import Path
import numpy as np
from mq77_inputs import seal, load
from mq177_stats import grouped
from mq181_stats import replay, historical, sections
from mq185_data import (BLIND, PHOTO, OLD, require, same, receipt, digest, dump, array, run, TAGS,
                        old_code, photo, versions)
from mq185_check import METHODS, PAIRS, sources

PRIOR = "7a767e94f3af5d0531c33e7c386d1b2209724890287490d4ddc7121336a60f91"
NAMES = METHODS+("Full",)


def code():
    return sources()+[PRIOR]+[digest(Path(__file__).with_name(f"mq{tag}.py"))
                             for tag in ("177_stats","181_stats","185_stats")]


def paired(a,b):
    require(a.dtype==b.dtype==bool and a.shape==b.shape and a.ndim==2,"paired masks")
    return dict(gain=(a&~b).sum(0).tolist(),loss=(~a&b).sum(0).tolist())


def compare(x,y,v,w):
    both = (v!=0)&(w!=0)
    hits = paired(x,y)
    hits.update(common=int(both.sum()),left=int(x[both,0].sum()),right=int(y[both,0].sum()),
                common_gain=int((x[both,0]&~y[both,0]).sum()),common_loss=int((~x[both,0]&y[both,0]).sum()))
    return hits


def subset(hits,tools,groups):
    require(hits.shape==(len(groups),len(NAMES),3) and hits.dtype==bool
            and tools.shape==(len(groups),len(METHODS)),"subset")
    rows = {}
    for j,name in enumerate(METHODS):
        on = tools[:,j]!=0
        x = hits[:,j]
        same(x[~on],hits[~on,-1])
        same(x[on],np.repeat(x[on,:1],3,axis=1))
        rows[name] = dict(correct=x.sum(0).tolist(),direct=int(on.sum()),direct_hits=int(x[on,0].sum()),
                          fallback=int((~on).sum()),vs_full=paired(x,hits[:,-1]))
    comparisons = {}
    for left,right in PAIRS:
        i,j = METHODS.index(left),METHODS.index(right)
        comparisons[left+"-"+right] = compare(hits[:,i],hits[:,j],tools[:,i],tools[:,j])
    return dict(n=len(hits),groups=len(set(groups)),Full=hits[:,-1].sum(0).tolist(),
                methods=rows,comparisons=comparisons)


def reference(ans,old,ref):
    same(ans[:,NAMES.index("Full")],old[:,0])
    for key,name in (("A","AnkleC"),("B","B"),("C","C")):
        same(ans[:,NAMES.index(key)],ref[:,OLD.index(name)])


def cross_check(ans,ix,record):
    for left,right in PAIRS:
        i,j = NAMES.index(left),NAMES.index(right)
        gap = np.count_nonzero(ans[ix,i]!=ans[ix,j],axis=0)
        same(gap,record[left+"-"+right]["changed"])


def score(root,folder,pin,out):
    rec = receipt(folder/"blind",pin,sources())
    receipt(folder/"panel",rec["panel"],versions())
    blind = load(folder/"blind/recount.json")
    same(blind["methods"],METHODS)
    prev = run(root,"181_transfer")
    receipt(prev/"panel",PHOTO,photo())
    receipt(prev/"blind",BLIND,old_code())
    require(seal(prev/"scored",PRIOR)["blind"]==BLIND,"reference seal")
    original = array(prev/"scored/hits.npz")
    refs,cache,result = [],{},dict(order=NAMES,panels={})
    for q,tag in enumerate(TAGS):
        d,a = [array(prev/k/(tag+".npz")) for k in ("panel","blind")]
        hist,ref,rev = historical(root,q,d,a)
        refs.append(rev)
        same(original[tag],ref)
        z = array(folder/"blind"/(tag+".npz"))
        same(z["sha"],d["sha"])
        same(z["ids"],d["ids"])
        ix = d["main"]
        ans = np.concatenate((z["answer"],d["votes"][:,None]),axis=1)
        record = blind["panels"][tag]
        reference(ans,d["answer"],a["answer"])
        hits = np.repeat(hist[:,:1],len(NAMES),axis=1)
        hits[ix] = replay(d["answer"][ix],hist[ix],ans[ix])
        reference(hits,hist,ref)
        cache[tag] = hits
        by,grouped_rows = {},{}
        for name,r in sections(d,q):
            rows = ix[r]
            g = d["group"][rows]
            table = subset(hits[rows],z["tools"][r],g)
            by[name] = table
            if name in record:
                cross_check(ans,rows,record[name])
                estimates = {}
                for k,pair in table["comparisons"].items():
                    maximum = record[name][k]
                    require(maximum["common"]==pair["common"] and
                            (np.array(pair["gain"])+pair["loss"]<=maximum["changed"]).all(),"bound")
                    left,right = [NAMES.index(t) for t in k.split("-")]
                    delta = hits[rows,left,0].astype(int)-hits[rows,right,0]
                    estimates[k] = grouped(delta,g)
                grouped_rows[name] = estimates
        totals = dict(zip(NAMES,hits.sum(0).tolist(),strict=True))
        result["panels"][tag] = dict(all_rows=totals,n=len(hits),sections=by,paired=grouped_rows)
        for key in grouped_rows:
            print(tag,key,grouped_rows[key]["R-D"])
            print([(k,row["correct"][0]) for k,row in by[key]["methods"].items()],"Full",by[key]["Full"])
    require(len(set(refs))==1,"historical reference")
    out.mkdir()
    np.savez(out/"hits.npz",**cache)
    dump(out/"results.json",result)
    dump(out/"seal.json",dict(blind=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,t in (("root",Path),("folder",Path),("pin",str),("out",Path)):
        p.add_argument(key,type=t)
    score(**vars(p.parse_args()))
