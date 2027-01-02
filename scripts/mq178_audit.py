"""Recount MQ178 decisions and transfer results from local raw scores.

python -B scripts/mq178_audit.py RUNS RUN PIN NEW_JSON [--score SCORE_PIN]
The first pass is blind. The second uses the saved hit masks and box overlap,
without reopening the proxy labels.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import dump, read
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq84_views import requests
from mq150_data import same, run, HICO, LOCKED
from mq163_audit import box_hit
from mq164_inputs import bind
from mq176_audit import independent, region
from mq177_audit import check_dist
from mq178_readout import frozen
from mq178_score import versions

ORDER = ("X","D","N","P","C","L","R","B","J")


def replay(root,folder,pin):
    x = frozen(folder/"blind",pin)
    meta = load(folder/"blind/seal.json",pin)
    seal(folder/"panel",meta["parent"])
    cov = load(folder/"blind/coverage.json")
    _,_,_,rows = bind(root)
    views = [r for r in rows if r["panel"]=="transfer"]
    indices = [r["i"] for r in views]
    same(x["ix"],indices)
    same(x["votes"][:,:,:5],x["baseline"])
    same(x["fee"][:,:,:5],x["tokens"])
    same(np.flatnonzero(x["state"]==3),indices)
    same(x["h"][indices],[r["h"] for r in views])
    stamps = load(folder/"panel/stamps.json")
    for v,z in zip(views,stamps,strict=True):
        _,old = requests(v)
        require(old==v["stamps"] and old["L"]==[[s,z["texts"]["L"]] for s in z["rgb"]],
                "anchor pixels")
        text = "Which hand of the person in the gray box is holding the "+v["im"]["name"].replace("_"," ")+"?"
        for k,c in (("R","red"),("B","blue")):
            line = text+f"\nIs the hand marked by the {c} ring the answer to the question above? Respond with Yes or No."
            require(sha256(line.encode()).hexdigest()==z["texts"][k],"question")
    for j,m in enumerate(MODELS):
        seal(folder/m,meta["captures"][j])
        pred = np.tile(x["votes"][:,j,0,None],(1,4))
        tokens = np.tile(x["fee"][:,j,0,None],(1,4))
        records = read(folder/m/"scores.jsonl")
        for n,(r,i) in enumerate(zip(records,indices,strict=True)):
            require(n==r["i"] and r["stamp"]==stamps[n], "record order")
            ticket,_,col,(red,blue) = independent(r,int(x["h"][i]))
            pred[i] = ticket[:4]
            a,b = red[1]-red[0],blue[0]-blue[1]
            np.testing.assert_allclose(x["margins"][n,j],[sum(col)/2,a,b,(a+b)/2],atol=1e-10)
            l,t,u = [sum(r["values"][s]["tokens"]) for s in ("L","R","B")]
            tokens[i] = (l,t,u,t+u)
        same(pred,x["votes"][:,j,5:])
        same(tokens,x["fee"][:,j,5:])
        calls = x["calls"][:,j]
        same(calls.sum(0),[354,484,354,114,354,354,354,354,610])
        same(calls[:,1],np.full(242,2))
        base = 2*(abs(x["state"])!=1)
        for b,k in enumerate(ORDER):
            goal = (np.full(242,2) if k=="D" else base*(~x["active"]) if k=="P"
                    else base+2*(x["state"]==3) if k=="J" else base)
            same(calls[:,b],goal)
            row = cov["models"][m]["work"][k]
            same([row["calls"],row["tokens"],row["dual_calls"],row["dual_tokens"]],
                 [sum(goal),sum(x["fee"][:,j,b]),sum(goal[indices]),sum(x["fee"][indices,j,b])])
    return x,dict(views=2*len(views), inputs=1536, slots=int(x["votes"].size),fees=18)


def joint_boxes(root,x):
    ref = run(root,"90_grounding")/"locked"
    seal(ref,LOCKED)
    routes = run(root,"128_hico")
    seal(routes/"selected",seal(routes/"blind",HICO)["selected"])
    items = load(ref/"evidence.json")[112:354]
    boxes = load(routes/"selected/routes.json")[112:354]
    same(x["sha"],[r["sha"] for r in boxes])
    same(x["sha"],[r["sha"] for r in items])
    return np.array([box_hit(r["boxes"]["P"],v["obj"]) for r,v in zip(boxes,items,strict=True)])


def verify_delta(item,p,q,hit,prior):
    d = hit.astype(int)-prior
    same([item[k] for k in ("changed","fixed","harmed","net")],
         [sum(p!=q),sum(d==1),sum(d==-1),sum(d)])
    return d


def recount(root,folder,pin,score,x,counts):
    path = folder/"scored"
    record = seal(path,score)
    require(record["parent"]==pin and record["code"]==versions(), "score version")
    report = load(path/"results.json")
    with np.load(path/"checks.npz",allow_pickle=False) as s:
        mask,box,ref = s["hits"],s["box"],s["ref"]
    y = x["votes"][:,1,0]*np.where(mask[:,1],1,-1)
    same(mask,x["votes"][:,:,0]==y[:,None])
    same(box,joint_boxes(root,x))
    same([sum(ref!=0),sum((ref!=0)&(ref==x["h"]))],
         [report["reference"]["available"],report["reference"]["aligned"]])
    ps, tested, blocks = [],0,0
    dual = x["h"]!=0
    for name,keep in (("all",np.ones(242,bool)),("dual",dual),
                      ("clean",x["clean"]),("clean_dual",dual&x["clean"])):
        v,g,truth = x["votes"][keep],x["group"][keep],y[keep]
        row = report["scopes"][name]
        same([row["groups"],row["n"],row["box"]],[len(set(g)),len(g),sum(box[keep])])
        stream = region(g)
        for kind,valid in (("side",np.ones(len(g),bool)),("joint",box[keep])):
            good = (v==truth[:,None,None]) & valid[:,None,None]
            for b,k in enumerate(ORDER):
                r = row[kind]["common"][k]
                missed = good[:,:,b].sum(1)==0
                same([r["both_correct"],r["both_missed"],r["both_answered_missed"],r["both_wrong_side"]],
                     [(good[:,:,b].sum(1)==2).sum(),sum(missed),
                      sum(missed&np.all(v[:,:,b]!=0,axis=1)),sum((v[:,:,b]==-truth[:,None]).all(1))])
                for j,m in enumerate(MODELS):
                    item = row[kind]["models"][m][k]
                    correct = good[:,j,b]
                    same([item["correct"],item["empty"]],[sum(correct),sum(v[:,j,b]==0)])
                    macro = np.mean([correct[g==a].mean() for a in set(g)])
                    np.testing.assert_allclose(item["macro_pct"],100*macro,atol=1e-10)
                    for key in (("L","N","P","C","X","D") if k=="R" else () if k=="L" else ("L",)):
                        idx = ORDER.index(key)
                        d = verify_delta(item["vs_"+key],v[:,j,b],v[:,j,idx],correct,good[:,j,idx])
                        if k=="R" and key=="L":
                            z = item["contrast"]
                            check_dist(d,g,z,stream)
                            tested += 1
                            delta = [d[g==a].sum() for a in set(g)]
                            same(item["noun_wins_ties_losses"],[sum(np.sign(delta)==p) for p in (1,0,-1)])
                            np.testing.assert_allclose(item["macro_delta_pp"],
                                100*np.mean([d[g==a].mean() for a in set(g)]),atol=1e-10)
                            if name=="all":
                                for a in set(g):
                                    t = item["by_noun"][str(a)]
                                    same([t["n"],t["net"]],[sum(g==a),sum(d[g==a])])
                                    np.testing.assert_allclose(t["leave_pp"],100*d[g!=a].mean())
                                if kind=="side":
                                    ps.append((z["p"],z["holm"]))
                    blocks += 1
    (a,p),(b,q) = sorted(ps)
    same([p,q],[min(1.,2*a),min(1.,max(2*a,b))])
    for j,m in enumerate(MODELS):
        l,r,p = (x["votes"][:,j,k] for k in (5,6,3))
        bins = {k:[] for k in ("agree","oppose","tie","absent")}
        for i in np.flatnonzero(dual):
            choice = ("absent" if not x["active"][i] else "tie" if not l[i]
                      else "agree" if l[i]==p[i] else "oppose")
            bins[choice].append(i)
        for name,s in bins.items():
            tally = report["partition"][m][name]
            same([tally["n"],tally["box"],tally["L_missed"]],[len(s),sum(box[s]),sum(l[s]!=y[s])])
            for kind,z in (("side",np.ones(len(s),bool)),("joint",box[s])):
                verify_delta(tally[kind],r[s],l[s],(r[s]==y[s])&z,(l[s]==y[s])&z)
    counts.update(method_blocks=blocks,contrasts=tested,resamples=10000,holm=2,partitions=8)


def main(root,folder,pin,out,score=None):
    x,counts = replay(root,folder,pin)
    if score is not None:
        recount(root,folder,pin,score,x,counts)
    dump(out,counts)
    print(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--score")
    main(**vars(cli.parse_args()))
