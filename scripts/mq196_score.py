"""Score sealed MQ196 votes with historical correctness masks only.

python -B scripts/mq196_score.py RUNS BLIND PIN NEW_DIR
Reports overall, stratified, paired and reference-frame disagreement effects.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq77_inputs import seal as validate, load
from mq150_data import run, array
from mq177_stats import grouped
from mq180_data import same, require, receipt, dump
from mq181_stats import historical, replay, sections
from mq185_stats import paired, compare
from mq193_fit import sources, seal
from mq196_lock import METHODS, NAMES, PAIRS, TAGS, OLD, BLIND, code as locked, archive

PREVIOUS = "7a767e94f3af5d0531c33e7c386d1b2209724890287490d4ddc7121336a60f91"


def code():
    return locked()+[PREVIOUS]+sources("177_stats","181_stats","185_stats","196_score")


def stratum(hits,tools,answers,groups):
    require(len(groups)>0 and hits.shape==answers.shape==(len(groups),len(NAMES),3)
            and tools.shape==(len(groups),len(METHODS)) and hits.dtype==bool,"stratum")
    same(hits&(answers==0),False)
    methods = {}
    for j,name in enumerate(NAMES):
        use = tools[:,j]!=0 if name!="Full" else np.zeros(len(groups),bool)
        z = hits[:,j]
        same(z[~use],hits[~use,-1])
        same(z[use],np.repeat(z[use,:1],3,axis=1))
        methods[name] = dict(correct=z.sum(0).tolist(),direct=int(use.sum()),
                         direct_hits=int(z[use,0].sum()),unanswered=(answers[:,j]==0).sum(0).tolist(),
                         vs_full=paired(z,hits[:,-1]))
    contrasts = {}
    for a,b in PAIRS:
        i,j = NAMES.index(a),NAMES.index(b)
        v,w = hits[:,i],hits[:,j]
        change = (answers[:,i]!=answers[:,j]).sum(0)
        stats = paired(v,w) if b=="Full" else compare(v,w,tools[:,i],tools[:,j])
        require((np.array(stats["gain"])+stats["loss"]<=change).all(),"change bound")
        contrasts[a+"-"+b] = dict(**stats,changed=change.tolist())
    return dict(n=len(groups),groups=len(set(groups)),methods=methods,contrasts=contrasts)


def partitions(tools):
    diff = tools[:,0]!=tools[:,1]
    yield "axes_agree",np.flatnonzero(~diff)
    yield "axes_differ",np.flatnonzero(diff)


def shuffle(a,hits,answers,ix):
    result = {}
    for k,key in (("Q","q"),("Four","f")):
        draws = a[k]
        real = a[key]
        r = np.arange(len(ix))
        j = NAMES.index(k)
        z,v = hits[ix,:,0],answers[ix,:,0]
        same(z[r,real],z[:,j])
        same(v[r,real],v[:,j])
        same(draws<0,np.broadcast_to(real<0,draws.shape))
        alt = v[r,draws]!=v[:,j]
        success = z[r,draws].sum(1)
        result[k] = dict(observed=int(z[:,j].sum()),reps=len(draws),
           mean=float(success.mean()),interval=np.percentile(success,[2.5,97.5]).tolist(),
           choices_moved=int((draws!=real).any(0).sum()),answers_moved=int(alt.any(0).sum()),
           average_changed=float(alt.sum(1).mean()),max_changed=int(alt.sum(1).max()))
    return result


def recover(root,q,d,old,new,ref):
    hist,checked,rev = historical(root,q,d,old)
    same(checked,ref)
    for key in ("ids","sha"):
        same(d[key],new[key])
    ix = d["main"]
    answer = new["answer"]
    same(answer[:,-1],d["votes"])
    hits = np.repeat(hist[:,:1],len(NAMES),axis=1)
    hits[ix] = replay(d["answer"][ix],hist[ix],answer[ix])
    for name in ("C","B"):
        i,j = NAMES.index(name),OLD.index(name)
        same(answer[:,i],old["answer"][:,j])
        same(hits[:,i],ref[:,j])
    outside = np.ones(len(answer),bool)
    outside[ix] = False
    same(answer[outside],np.repeat(d["votes"][outside,None],len(NAMES),axis=1))
    return hits,rev


def score(root,folder,pin,out):
    receipt(folder,pin,locked())
    recount = load(folder/"recount.json")
    same(recount["order"],list(NAMES))
    prev = run(root,"181_transfer")
    archive(prev)
    require(validate(prev/"scored",PREVIOUS)["blind"]==BLIND,"scores")
    prior = array(prev/"scored/hits.npz")
    refs,cache = [],{}
    result = dict(order=NAMES,primary=["173_rgb","eligible","Q-B",0],panels={})
    for q,tag in enumerate(TAGS):
        d,old = [array(prev/k/(tag+".npz")) for k in ("panel","blind")]
        new = array(folder/(tag+".npz"))
        hits,rev = recover(root,q,d,old,new,prior[tag])
        refs.append(rev)
        cache[tag] = hits
        rows,stats = {},{}
        record = recount["panels"][tag]
        for key,r in [*sections(d,q),*partitions(new["tools"])]:
            if not len(r):
                rows[key] = {"n":0}
                continue
            sel = d["main"][r]
            groups = d["group"][sel]
            z = stratum(hits[sel],new["tools"][r],new["answer"][sel],groups)
            rows[key] = z
            if key in ("eligible","unlinked"):
                comp = {}
                for a,b in PAIRS:
                    label = a+"-"+b
                    i,j = NAMES.index(a),NAMES.index(b)
                    same(z["contrasts"][label]["changed"],record[key]["bounds"][label]["changed"])
                    comp[label] = grouped(hits[sel,i,0].astype(int)-hits[sel,j,0],groups)
                stats[key] = comp
                print(tag,key,comp["Q-B"])
                print("column 0",[(k,v["correct"][0]) for k,v in z["methods"].items()])
        all_rows = dict(zip(NAMES,hits.sum(0).tolist(),strict=True))
        result["panels"][tag] = dict(sections=rows,paired=stats,n=len(hits),all_rows=all_rows,
                                    shuffle=shuffle(new,hits,new["answer"],d["main"]))
    require(len(set(refs))==1,"historical reference")
    out.mkdir()
    np.savez(out/"hits.npz",**cache)
    dump(out/"results.json",result)
    seal(out,code(),pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(p.parse_args()))
