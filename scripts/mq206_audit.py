"""Audit MQ206 using ordered camera assignments and scalar pair counts.

python -B scripts/mq206_audit.py RUN SCORE_PIN MQ180 MQ205 NEW_JSON
Rebuild both schemes, archive controls, all subsets and person-level tests.
"""
from pathlib import Path
import sys
import numpy as np
from mq205_audit import inference
from mq206_score import code,json_at,EVAL,historical
from mq206_fit import CROSS,code as trained,same,receipt,require,table,dump

NAMES = ("same","other","original","height")


def vote(x,eps=1e-7):
    return int(x>eps)-int(x< -eps)


def view_order(a,f,e,hist,old):
    z = np.zeros((3,4,130,2),int)
    with np.load(old/"panel/fit.npz",allow_pickle=False) as d:
        t = d["targets"][hist["rid"]][:,[0,2]]
    same(e["rid"],hist["rid"])
    same(e["flags"],hist["flags"])
    same(t,hist["target"])
    for i in range(130):
        for v in (0,1):
            ix = 2*i+v
            c,b = t[i,v]
            same(e["y"][i,v],[vote(b),vote(c)])
            for k in range(3):
                if k==2:
                    uv = hist["uv"][ix]
                    raw = e["projected"][:,ix]
                    src,body = hist["raw"][i,v,:2]
                    ok = True
                else:
                    uv = a["uv"][k,ix]
                    raw = f["raw"][:,k,ix]
                    src,body = a["raw"][k,ix,:2]
                    ok = bool(a["good"][k,ix])
                same(e["body"][k,i,v],vote(body) if ok else 0)
                if ok:
                    z[k,:,i,v] = [vote(raw[v]),vote(raw[1-v]),vote(src),vote(uv[7,1]-uv[6,1],1e-9)]
    same(z,e["z"])
    return t


def subsets(k,t,e):
    out = {key:[] for key in ("all","reverse","same","other","aligned","conflict",
                               "uncertain","aligned_reverse")}
    for i,targets in enumerate(t):
        out["all"].append(i)
        kind = "other" if abs(targets).min()<100 else (
               "reverse" if targets[0,0]*targets[1,0]<0 else "same")
        flags = list(e["flags"][int(k==1),2*i:2*i+2])
        pos = "aligned" if flags==[1,1] else "conflict" if -1 in flags else "uncertain"
        out[kind].append(i)
        out[pos].append(i)
        if kind=="reverse" and pos=="aligned":
            out["aligned_reverse"].append(i)
    return out


def check_pair(ids,p,q,truth,b):
    x,y = [((v==truth)&(v!=0))[ids] for v in (p,q)]
    a,c = x.all(1),y.all(1)
    changed = p[ids]!=q[ids]
    return dict(gain=int(sum(a&~c)),loss=int(sum(c&~a)),net=int(sum(a)-sum(c)),
             both=int(sum(a&c)),neither=int(sum(~(a|c))),changed_views=int(changed.sum()),
             changed_times=int(sum(changed.any(1))),gain_views=int((x&~y).sum()),
             loss_views=int((y&~x).sum()),changed_both_fail=int(sum(changed.any(1)&~a&~c)),
             joint_net=int(sum(a&b[ids])-sum(c&b[ids])))


def verify_groups(t,e,r):
    y = e["y"][:,:,1]
    for k,route in enumerate(("center","largest","projection")):
        z = e["z"][k]
        b = ((e["body"][k]==e["y"][:,:,0])&(e["body"][k]!=0)).all(1)
        u = r[route]
        for key,indices in subsets(k,t,e).items():
            q = u["sets"][key]
            same(len(indices),q["n"])
            for m,name in enumerate(NAMES):
                tab = q["methods"][name]
                winners = [[bool(z[m,i,j] and z[m,i,j]==y[i,j]) for j in (0,1)] for i in indices]
                same([tab["left"],tab["right"],tab["both"],tab["four"]],
                     [sum(p[0] for p in winners),sum(p[1] for p in winners),sum(map(all,winners)),
                      sum(all(v) and b[i] for i,v in zip(indices,winners,strict=True))])
                same([tab["flipped"],tab["missing"],tab["incomplete"]],
                     [sum(z[m,i,0]*z[m,i,1]<0 for i in indices),int((z[m,indices]==0).sum()),
                      sum(0 in z[m,i] for i in indices)])
                if m<3:
                    require(q["vs_height"][name]==check_pair(indices,z[m],z[3],y,b),"height")
            require(q["change"]==check_pair(indices,z[1],z[0],y,b),"transfer")
        ok = ((z==y)&(z!=0)).all(2)
        diff = ok[1].astype(int)-ok[0]
        same(u["person"],ok.reshape(4,13,10).sum(2).T)
        inference(diff.tolist(),u["test"])
        inference((diff*b).tolist(),u["joint"])
    require(r["primary"]==r["center"]["test"],"primary")


def audit(run,pin,old,cross,path):
    bp = receipt(run/"scored",pin,code())["parent"]
    require(receipt(run/"blind",bp,trained())["parent"]==CROSS,"lock")
    require(receipt(cross/"scored",EVAL,historical())["parent"]==CROSS,"previous")
    a = table(cross/"blind/votes.npz")
    f = table(run/"blind/fitted.npz")
    e = table(run/"scored/evaluation.npz")
    hist = table(cross/"scored/evaluation.npz")
    t = view_order(a,f,e,hist,old)
    verify_groups(t,e,json_at(run/"scored/results.json"))
    info = dict(routed_views=int(e["z"].size),reference_values=int(e["y"].size),
                sets=24,paired_comparisons=96,tests=6,discrepancies=0)
    dump(path,info)
    print(info)


if __name__=="__main__":
    run,pin,old,cross,out = sys.argv[1:]
    audit(Path(run),pin,Path(old),Path(cross),Path(out))
