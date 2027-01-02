"""Recompute MQ179 inputs and all logits, then optionally recount proxy matches.

python -B scripts/mq179_audit.py RUNS OLD RUN PIN NEW_JSON [--score SCORE_PIN]
Only the second pass may open the previous hit masks.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import dump, read
from mq58_capture import inputs
from mq77_policy import require
from mq77_inputs import load, seal
from mq111_geometry import pairs
from mq111_capture import views
from mq112_inputs import PAIRED
from mq150_data import same, run
from mq176_audit import independent, region
from mq177_audit import check_dist
from mq178_readout import frozen as previous
from mq179_roster import PANEL
from mq179_readout import frozen, VOTES
from mq179_score import PRIOR, versions

NAMES = ("L","R","B","J")
CONDITIONS = ("QO","GO","QC","QT","GC","GT")


def fingerprints(r,masks):
    pairs_old,_ = inputs(r)
    ims = views(pairs_old,masks)
    rgb = {k:[sha256(im.tobytes()).hexdigest() for im,_ in ims[v]]
           for k,v in zip("OCT","BCT",strict=True)}
    stamps = {}
    for c in CONDITIONS:
        noun = r["name"].replace("_"," ") if c[0]=="Q" else "object"
        question = "Which hand of the person in the gray box is holding the "+noun+"?"
        text = {"L":question+"\nIdentify the hand by the color of the ring on it. "
                "Respond with a single color word."}
        for k,color in (("R","red"),("B","blue")):
            text[k] = question+f"\nIs the hand marked by the {color} ring the answer to " \
                               "the question above? Respond with Yes or No."
        stamps[c] = dict(rgb=rgb[c[1]],texts={k:sha256(v.encode()).hexdigest()
                                             for k,v in text.items()})
    return stamps


def replay(root,old,folder,pin):
    x = frozen(folder/"blind",pin)
    info = load(folder/"blind/seal.json",pin)
    seal(folder/"panel",info["parent"])
    first = previous(old/"blind",VOTES)
    parent = load(old/"blind/seal.json",VOTES)
    seal(old/"panel",PANEL)
    rows = load(old/"panel/requests.json")
    lookup = {r["sha"]:pos for pos,r in enumerate(rows)}
    stamps,use = [],[]
    for r,masks in pairs(run(root,"111_occlusion")/"paired",PAIRED):
        if 112<=r["i"]<354:
            j = lookup.pop(r["sha"])
            same(first["ix"][j],r["i"]-112)
            use.append(j)
            stamps.append(fingerprints(rows[j],masks))
    same(x["pos"],use)
    same(x["ix"],first["ix"][use])
    for k in ("h","group","sha","clean"):
        same(x[k],first[k][x["ix"]])
    require(len(stamps)==76 and len(set(x["group"]))==20,"panel")
    coverage = load(folder/"blind/coverage.json")
    for m,key in enumerate(("q4","q8")):
        seal(old/key,parent["captures"][m])
        seal(folder/key,info["captures"][m])
        orig = read(old/key/"scores.jsonl")
        new = read(folder/key/"scores.jsonl")
        combined = np.zeros((6,3),float)
        for i,(row,z,pos) in enumerate(zip(new,stamps,use,strict=True)):
            require(i == row["i"] and row["stamp"] == z and orig[pos]["stamp"] == z["QO"],
                    "raw stimulus")
            for a,c in enumerate(CONDITIONS):
                block = orig[pos]["values"] if a==0 else row["values"][c]
                v,_,col,(red,blue) = independent(dict(values=block),int(x["h"][i]))
                m1, m2 = red[1]-red[0],blue[0]-blue[1]
                values = np.array([sum(col)/2,m1,m2,(m1+m2)/2])*int(x["h"][i])
                same(v[:4],x["answer"][i,m,a])
                np.testing.assert_allclose(values,x["margins"][i,m,a],atol=1e-10,rtol=1e-10)
                same(x["fees"][i,m,a],[sum(block[k]["tokens"]) for k in "LRB"])
                combined[a] += np.array([block[k]["seconds"] for k in "LRB"])
        meta = coverage["models"][key]
        for a,c in enumerate(CONDITIONS):
            for b,k in enumerate(NAMES):
                v = meta["work"][c][k]
                sl = b if b < 3 else slice(1,3)
                same(v["inputs"],152 if b<3 else 304)
                same(v["tokens"],x["fees"][:,m,a,sl].sum())
                np.testing.assert_allclose(v["forward_s"],combined[a,sl].sum())
        for name,a,b in (("question_O",0,1),("question_C",2,4),("question_T",3,5),
                         ("position_Q",2,3),("position_G",4,5),("original_QC",0,2),
                         ("original_QT",0,3),("original_GC",1,4),("original_GT",1,5)):
            for k,method in enumerate(NAMES):
                check = meta["changes"][name][method]
                lhs,rhs = x["answer"][:,m,a,k],x["answer"][:,m,b,k]
                tied = (lhs==0)|(rhs==0)
                same([check["same"],check["opposite"],check["unresolved"]],
                     [sum((lhs==rhs)&~tied),sum((lhs!=rhs)&~tied),sum(tied)])
    return x,first,dict(n=76,unique_views=456,new_inputs=4560,reused_inputs=912,
                        decision_slots=int(x["answer"].size),fees=48,changes=72)


def triplet(d):
    return [sum(d>0),sum(d==0),sum(d<0)]


def recount(x,first,old,folder,pin,score,counts):
    record = seal(folder/"scored",score)
    require(record["parent"]==pin and record["code"]==versions(),"output source")
    seal(old/"scored",PRIOR)
    with np.load(old/"scored/checks.npz",allow_pickle=False) as source:
        hits,box = source["hits"],source["box"]
    baseline = first["votes"][:,:,0]
    original = baseline[:,1]*(2*hits[:,1].astype(int)-1)
    same(baseline==original[:,None],hits)
    report = load(folder/"scored/results.json")
    same(report["cells"],CONDITIONS)
    same(report["methods"],NAMES)
    g,ix = x["group"],x["ix"]
    stream = region(g)
    ps,total = [],0
    masks = [("primary",np.ones(76,bool)),("clean",first["clean"][ix]),
             ("box",box[ix]),("miss",~box[ix])]
    for m,key in enumerate(("q4","q8")):
        r = report["models"][key]
        for idx in (np.arange(242),first["ix"],np.flatnonzero(first["active"]),ix):
            same(r["anchors"][str(len(idx))],(first["votes"][idx,m,5:9]==original[idx,None]).sum(0))
        for name,mask in masks:
            scope = r["scopes"][name]
            same([scope["n"],scope["groups"]],[sum(mask),len(set(g[mask]))])
            votes = x["answer"][mask,m]
            truth = original[ix[mask],None,None]
            hits = (votes==truth).astype(int)
            effect = hits.transpose(0,2,1) @ np.array([0,0,1,-1,-1,1])
            for b,k in enumerate(NAMES):
                v = scope["methods"][k]
                a,h = votes[:,:,b],hits[:,:,b]
                same(v["counts"],h.sum(0))
                same(v["empty"],(a==0).sum(0))
                same(v["interaction"],effect[:,b].sum())
                same(v["noun_changed"],(a[:,[0,2,3]]!=a[:,[1,4,5]]).sum(0))
                same(v["vs_O"],(a[:,2:]!=a[:,[0,0,1,1]]).sum(0))
                for key2,c,t in (("Q",2,3),("G",4,5)):
                    audit = v[key2]
                    same([audit["net"],audit["loss_if_T"],audit["gain_if_T"],audit["changed"]],
                         [h[:,c].sum()-h[:,t].sum(),sum(h[:,c]>h[:,t]),
                          sum(h[:,c]<h[:,t]),sum(a[:,c]!=a[:,t])])
                    mag = x["margins"][mask,m,:,b]
                    gap = truth[:,0,0]*(mag[:,c]-mag[:,t])
                    same(audit["margin_C_vs_T"],triplet(np.where(abs(gap)<=1e-12,0,gap)))
                if b:
                    d = h-hits[:,:,0]
                    extra = effect[:,b]-effect[:,0]
                    same(v["vs_L"],sum(extra))
                    same(v["images"],triplet(extra))
                    same([v["fixed"],v["harmed"],v["net"]],
                         [(d>0).sum(0),(d<0).sum(0),d.sum(0)])
                    if name=="primary":
                        check_dist(extra,g,v["contrast"],stream)
                        groups = [extra[g==t] for t in sorted(set(g))]
                        same(v["groups"],triplet(np.array([sum(a) for a in groups])))
                        np.testing.assert_allclose(v["macro_pp"],100*np.mean([a.mean() for a in groups]))
                        if k=="R":
                            same([z["n"] for z in v["per_group"]],[len(a) for a in groups])
                            same([z["delta"] for z in v["per_group"]],[a.sum() for a in groups])
                            ps.append((v["contrast"]["p"],v["contrast"]["holm"]))
                total += 1
    (a,x1),(b,x2) = sorted(ps)
    same([x1,x2],[min(1.,2*a),min(1.,max(2*a,b))])
    counts.update(method_blocks=total,intervals=6,resamples=10000,holm=2)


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
