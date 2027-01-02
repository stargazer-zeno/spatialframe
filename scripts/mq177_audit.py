"""Verify MQ177 with raw candidate logits and the previous training archive.

python -B scripts/mq177_audit.py RUNS OLD RUN PIN NEW_JSON [--score SCORE_PIN]
The first pass has no label access. The optional recount uses model 2's
historical hit mask and an alternative implementation of the group tests.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import dump, read
from mq8_vlm import tag
from mq33_inputs import image
from mq77_policy import require
from mq77_inputs import load, seal
from mq138_audit import coefficient_tail
from mq150_data import same, run
from mq176_audit import independent, region
from mq176_readout import frozen as previous
from mq176_roster import IMAGES
from mq177_readout import frozen, VOTES
from mq177_score import PRIOR, versions

NAMES = ("L","R","B","J")
CONDITIONS = ("QO","WO","QM","WM")


def fingerprints(r):
    """Restore each view from the donor table and integer translation."""
    q = {"Q":r["question"],"W":r["wrong"]}
    with image(r["photo"]) as im:
        colors = {}
        for p,shift in (("O",0),("M",r["dy"])):
            pts = [[a,b+shift] for a,b in r["xy"]]
            colors[p] = [sha256(tag(im,pts,t).tobytes()).hexdigest() for t in range(2)]
    part = r["part"]
    stamps = {}
    for c in CONDITIONS:
        question = q[c[0]]
        text = {"L":question+f"\nIdentify the {part} by the color of the ring on it. "
                "Respond with a single color word."}
        for k,color in (("R","red"),("B","blue")):
            text[k] = question+f"\nIs the {part} marked by the {color} ring the answer to " \
                               "the question above? Respond with Yes or No."
        stamps[c] = dict(rgb=colors[c[1]],texts={k:sha256(v.encode()).hexdigest()
                                                for k,v in text.items()})
    return stamps


def replay(root, old, folder, pin):
    x = frozen(folder/"blind",pin)
    info = load(folder/"blind/seal.json",pin)
    seal(folder/"panel", info["parent"])
    first = previous(old/"blind",VOTES)
    parent = load(old/"blind/seal.json",VOTES)
    source = run(root,"91_internvl")/"inputs"
    seal(source,IMAGES)
    by_id = {r["i"]:r for r in load(source/"rows.json")}
    rows = [by_id[i] for i in first["ids"][first["ix"]]]
    use = [j for j,r in enumerate(rows) if r["dy"] and r["donor"] is not None and r["xy"]]
    same(x["pos"],use)
    same(x["ix"],first["ix"][use])
    for key in ("h","linked","dy","part","donor"):
        same(x[key],[rows[j][key] for j in use])
    stamps = [fingerprints(rows[j]) for j in use]
    require(len(stamps) == 198 and len(set(x["linked"])) == 49, "panel")
    coverage = load(folder/"blind/coverage.json")
    for m,key in enumerate(("q4","q8")):
        seal(old/key,parent["captures"][m])
        seal(folder/key,info["captures"][m])
        orig = read(old/key/"scores.jsonl")
        new = read(folder/key/"scores.jsonl")
        combined = np.zeros((4,3),float)
        for i,(row,z,pos) in enumerate(zip(new,stamps,use,strict=True)):
            require(i == row["i"] and row["stamp"] == z and orig[pos]["stamp"] == z["QO"],
                    "raw stimulus")
            for a,c in enumerate(CONDITIONS):
                block = orig[pos]["values"] if a==0 else row["values"][c]
                v,_,col,(red,blue) = independent(dict(values=block),rows[pos]["h"])
                m1, m2 = red[1]-red[0],blue[0]-blue[1]
                values = np.array([sum(col)/2,m1,m2,(m1+m2)/2])*rows[pos]["h"]
                same(v[:4],x["answer"][i,m,a])
                np.testing.assert_allclose(values,x["margins"][i,m,a],atol=1e-10,rtol=1e-10)
                same(x["fees"][i,m,a],[sum(block[k]["tokens"]) for k in "LRB"])
                combined[a] += np.array([block[k]["seconds"] for k in "LRB"])
        meta = coverage["models"][key]
        for a,c in enumerate(CONDITIONS):
            for b,k in enumerate(NAMES):
                v = meta["work"][c][k]
                sl = b if b < 3 else slice(1,3)
                same(v["inputs"],396 if b<3 else 792)
                same(v["tokens"],x["fees"][:,m,a,sl].sum())
                np.testing.assert_allclose(v["forward_s"],combined[a,sl].sum())
        for name,a,b in (("question_O",0,1),("question_M",2,3),("position_Q",0,2),("position_W",1,3)):
            for k,method in enumerate(NAMES):
                check = meta["changes"][name][method]
                lhs,rhs = x["answer"][:,m,a,k],x["answer"][:,m,b,k]
                tied = (lhs==0)|(rhs==0)
                same([check["same"],check["opposite"],check["unresolved"]],
                     [sum((lhs==rhs)&~tied),sum((lhs!=rhs)&~tied),sum(tied)])
    return x,first,dict(n=198, unique_views=792, new_inputs=7128, reused_inputs=2376,
                        decision_slots=int(x["answer"].size), fees=32, changes=32)


def check_dist(d, g, expected, stream):
    ix, mat, den = stream
    grouped = np.bincount(ix,weights=d).astype(int)
    same([expected["n"],expected["groups"],expected["active"],expected["total"]],
         [len(d),len(set(g)),np.count_nonzero(grouped),sum(d)])
    same(expected["pp"],100*int(sum(d))/len(d))
    same(expected["p"],coefficient_tail(d,g))
    same(expected["interval_pp"],np.percentile(100*(mat@grouped)/den,[2.5,97.5]))
    leave = [100*int(d[g!=k].sum())/sum(g!=k) for k in set(g)]
    same(expected["leave_pp"],[min(leave),max(leave)])


def recount(x,first,old,folder,pin,score,counts):
    record = seal(folder/"scored",score)
    require(record["parent"] == pin and record["code"] == versions(),"output source")
    seal(old/"scored",PRIOR)
    hits = np.load(old/"scored/hits.npy",allow_pickle=False)
    y = first["full"][:,1]*(2*hits[:,1].astype(int)-1)
    same(first["full"]==y[:,None],hits)
    report = load(folder/"scored/results.json")
    same(report["cells"],CONDITIONS)
    same(report["methods"],NAMES)
    g = x["linked"]
    stream = region(g)
    ps, total = [],0
    masks = [("primary",x["dy"]!=0), ("up",x["dy"]<0), ("down",x["dy"]>0)]
    masks += [(p,x["part"]==p) for p in ("foot","hand","leg")]
    for m,key in enumerate(("q4","q8")):
        r = report["models"][key]
        truth = y[x["ix"]]
        for n,idx in ((609,np.arange(609)),(223,first["ix"])):
            same(r["anchors"][str(n)],(first["answer"][idx,m,1:5]==y[idx,None]).sum(0))
        for b,k in enumerate(NAMES):
            v = r["aligned"][k]
            values = x["margins"][:,m,:,b]*truth[:,None]
            same(v["empty"],(x["answer"][:,m,:,b]==0).sum(0))
            np.testing.assert_allclose(v["mean"],values.mean(0),atol=1e-12)
            np.testing.assert_allclose(v["median"],np.median(values,axis=0),atol=1e-12)
        for name,mask in masks:
            scope = r["scopes"][name]
            same([scope["n"],scope["groups"]],[sum(mask),len(set(g[mask]))])
            hits = (x["answer"][mask,m] == truth[mask,None,None]).astype(int)
            effect = hits.transpose(0,2,1) @ np.array([1,-1,-1,1])
            for b,k in enumerate(NAMES):
                v = scope["methods"][k]
                nums = hits[:,:,b].sum(0)
                same(v["counts"],nums)
                same([v["question_at_O"],v["question_at_M"],v["interaction"]],
                     [nums[0]-nums[1],nums[2]-nums[3],sum(effect[:,b])])
                if b:
                    d = hits[:,:,b]-hits[:,:,0]
                    extra = effect[:,b]-effect[:,0]
                    same(v["vs_L"],sum(extra))
                    same([v["fixed"],v["harmed"],v["net"]],
                         [(d>0).sum(0),(d<0).sum(0),d.sum(0)])
                    if name == "primary":
                        check_dist(extra,g,v["contrast"],stream)
                        check_dist(d[:,0],g,v["original"],stream)
                        if k == "R":
                            ps.append((v["contrast"]["p"],v["contrast"]["holm"]))
                total += 1
    (a,x1),(b,x2) = sorted(ps)
    same([x1,x2],[min(1.,2*a),min(1.,max(2*a,b))])
    counts.update(method_blocks=total, intervals=12, resamples=10000, holm=2)


def audit(root,old,folder,pin,out,score=None):
    x,first,summary = replay(root,old,folder,pin)
    if score is not None:
        recount(x,first,old,folder,pin,score,summary)
    dump(out,summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","old","folder","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--score")
    audit(**vars(cli.parse_args()))
