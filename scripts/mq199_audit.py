"""Recompute MQ199 interventions, paired changes and Shapley effects.

python -B scripts/mq199_audit.py RUN SCORE_PIN MQ198 MQ180 MQ197 OUTPUT
Use hip coverage, direct scalar polynomials and subset weights, without scoring helpers.
"""
from argparse import ArgumentParser
from itertools import combinations_with_replacement, product
from pathlib import Path
from math import dist
import numpy as np
from mq189_measure import JOINTS
from mq190_audit import locate, label
from mq199_data import inputs
from mq199_apply import params
from mq199_score import (code, receipt, read, applied, PANEL, json_at, dump, table,
                         same, require, HEADS, J, NAMES, ENDS)


def rebuild(rows,ref,d):
    states = []
    for i,(row,target) in enumerate(zip(rows,ref,strict=True)):
        match = locate(row,target)[J]
        states.append(match)
        original = row["choices"]["largest"][0]
        x,y = target[2:4].mean(0)
        covers = [j for j,(a,b,c,e) in enumerate(row["boxes"]) if j and a<=x<c and b<=y<e]
        change = match is False
        expected = covers[0] if change else original
        j = d["fixed"][i]
        same(d["choices"][i],[0 if match is None else 1 if match else -1,original,expected])
        same(d["src"][j],i)
        same(j!=i,change)
        same(d["xy"][j],[row["joints"][expected][k][:2] for k in JOINTS])
    tags = [label(states[i:i+2]) for i in range(0,130,2)]
    ids = [i for i in range(130) if tags[i//2]=="aligned"]
    same(ids,d["grid"][0])
    for mask,name in enumerate(NAMES):
        for ix,i in enumerate(ids):
            row = d["grid"][mask,ix]
            same(d["src"][row],i)
            xy = [ref[i,k] if part in name else d["xy"][i,k] for k,part in enumerate("TTTTKKAA")]
            same(xy,d["xy"][row])
    return tags


def recompute(d,theta):
    m,s,w,b = theta
    vals,votes = [],[]
    for idx,uv in enumerate(d["xy"]):
        mid,top = (tuple((p+q)/2) for p,q in ((uv[2],uv[3]),(uv[0],uv[1])))
        length = dist(mid,top)
        ok = all(d["valid"][idx]) and length>=1
        h = int(d["src"][idx])//10
        feat = [(p[q]-mid[q])/length for p in uv for q in (0,1)] if ok else [0.]*16
        phi = feat+[p*q for p,q in combinations_with_replacement(feat,2)]
        scores = [b[h,k]+sum((val-offset)*slope/std for val,offset,slope,std in
                  zip(phi,m[h,k],w[h,k],s[h,k],strict=True)) for k in range(3)]
        vals.append(scores)
        votes.append([0 if not ok or abs(t)<=1e-7 else 1 if t>0 else -1 for t in scores])
    return np.asarray(vals),np.asarray(votes)


def check_uncertainty(delta,info):
    net = np.array([sum(delta[t:t+5]) for t in range(0,65,5)])
    score = abs(sum(net))
    tail = sum(abs(np.dot(sig,net))>=score for sig in product((-1,1),repeat=13))/8192
    rng = np.random.default_rng(20270102)
    boot = rng.choice(net,size=(10000,13)).sum(1)*20/13
    lo,hi = np.percentile(boot,[2.5,97.5])
    leave = (net.sum()-net)*20/12
    s = info["uncertainty"]
    np.testing.assert_allclose([lo,hi,tail,min(leave),max(leave),net.mean()*20],
         [*s["interval_pp"],s["p"],*s["leave_pp"],info["macro_pp"]],atol=1e-10)


def recount(p,d,tags,y,ref,summary,stored):
    for k,key in enumerate(HEADS):
        old = p[:130,k].reshape(65,2)
        new = p[d["fixed"],k].reshape(65,2)
        actual = y[:,:,k]
        for tag,stats in summary.items():
            r = stats[key]
            ids = [i for i in range(65) if (tags[i]==tag if tag in tags else stored[tag][i])]
            same(len(ids),r["n"])
            a,b,c = [[int(all(z[i]==actual[i])) for i in ids] for z in (old,new,ref[:,:,k])]
            delta = [q-t for q,t in zip(b,a,strict=True)]
            same([sum(a),sum(b),sum(c)],[r[v]["both"] for v in ("original","replaced","projection")])
            common = [j for j,i in enumerate(ids) if 0 not in old[i] and 0 not in new[i]]
            rec = sum(q==1 and u==1 for q,u in zip(delta,c,strict=True))
            lost = sum(q==0 and u==1 for q,u in zip(a,c,strict=True))
            same([delta.count(1),delta.count(-1),rec,lost,len(common),sum(a[j] for j in common),
                  sum(b[j] for j in common)],[r[t] for t in ("gain","loss","recovered","prior_lost",
                                                        "common","old_common","new_common")])
            if tag=="all":
                check_uncertainty(delta,r)
                same([a,b,c],stored["success"][:,:,k])


def pairs(votes,d,y,stored,results):
    keep = d["grid"][0,::2]//2
    for end,name in enumerate(ENDS):
        for k,key in enumerate(HEADS):
            values = []
            for m,part in enumerate(NAMES):
                z = []
                for j,t in enumerate(keep):
                    left = d["grid"][m,2*j] if end!=2 else 2*t
                    right = d["grid"][m,2*j+1] if end!=1 else 2*t+1
                    z.append(int(votes[left,k]==y[t,0,k] and votes[right,k]==y[t,1,k]))
                same(z,stored["subsets"][end,m,:,k])
                same(sum(z),results[name][key]["sets"][part]["both"])
                values.append(np.asarray(z))
            for j,bit in enumerate((1,2,4)):
                # Shapley weights n!(2-n)!/3! for coalitions of size n, in sixths.
                paid = sum((2,1,2)[m.bit_count()]*(values[m|bit]-values[m])
                           for m in range(8) if m&bit==0)
                same(paid,stored["credits"][end,k,j])
                np.testing.assert_allclose(paid.sum()/6,results[name][key]["shapley"][NAMES[bit]]["net"])
            for i in range(1,8):
                div = sum((-1)**((i^m).bit_count())*values[m] for m in range(8) if (m|i)==i)
                same(div.sum(),results[name][key]["dividends"][NAMES[i]]["net"])


def audit(run,pin,past,old,prior,out):
    parent = receipt(run/"scored",pin,code())["parent"]
    require(receipt(run/"applied",parent,applied())["parent"]==PANEL,"source")
    d = read(run/"panel")
    rows,_,_,uv,_,_ = inputs(past)
    tags = rebuild(rows,uv,d)
    p = table(run/"applied/pred.npz")
    raw,z = recompute(d,params(old,prior))
    same(z,p["pred"])
    np.testing.assert_allclose(raw,p["values"],atol=1e-6,rtol=1e-10)
    s = table(past/"scored/evaluation.npz")
    a = table(run/"scored/evaluation.npz")
    y = np.sign(s["target"][:,:,[0,1,0]])
    same(y,s["y"])
    summary = json_at(run/"scored/results.json")["selection"]["summary"]
    for k in ("reverse","same","other"):
        same(a[k],s[k])
    recount(z,d,tags,y,s["ref"],summary,a)
    pairs(z,d,y,a,json_at(run/"scored/joints.json"))
    result = dict(views=len(rows),pairs=len(tags),polynomials=int(raw.size),max_gap_mm=float(abs(raw-p["values"]).max()),
                 transfers=len(summary)*3,subset_pairs=int(a["subsets"].size),
                 contributions=int(a["credits"].size),inference_checks=3,errors=0)
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("run","pin","past","old","prior","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(p.parse_args()))
