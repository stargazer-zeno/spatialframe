"""Independently check MQ208 sampling, camera routing and paired comparisons.

python -B scripts/mq208_audit.py RUN SCORED_PIN MQ180 NEW_JSON
Use raw detections, independent integer success counts and all sign flips.
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from mq205_audit import buckets,vote,verify
from mq206_audit import check_pair
from mq208_score import table,dump,receipt,locked,code,same,require,json_at,recover,records

NAMES = ("base","derivative","smooth","shift","augment")


def check_samples(roster,old,e):
    with np.load(old/"panel/aux.npz",allow_pickle=False) as z:
        clips,frames = z["clip"],z["frame"]
    with np.load(old/"panel/fit.npz",allow_pickle=False) as z:
        truth = z["targets"]
    for i,r in enumerate(roster):
        expected = 30*(i//6)+(22,23,25,26,27,28)[i%6]
        same(r["clip"],expected)
        uses = np.flatnonzero((clips==expected)&(frames%50==0))
        idx = uses[len(uses)//2]
        same([e["rid"][i],r["frame"]],[idx,frames[idx]])
        same(e["target"][i],truth[idx,[0,2]])
        for view,cam in enumerate((0,2)):
            values = truth[idx,cam]
            same(e["y"][i,view],[vote(values[1]),vote(values[0])])


def inference(x,r):
    changes = [sum(x[t:t+6]) for t in range(0,78,6)]
    same(changes,r["per_subject"])
    same(sum(changes),r["total"])
    same(r["people"],[sum(np.sign(v)==s for v in changes) for s in (1,0,-1)])
    values = [sum(a*b for a,b in zip(changes,h,strict=True)) for h in product((-1,1),repeat=13)]
    probs = sum(abs(v)>=abs(values[-1]) for v in values)/8192
    rng = np.random.default_rng(20270102)
    boot = [100*sum(changes[i] for i in rng.integers(13,size=13))/78 for _ in range(10000)]
    loo = [100*(sum(changes)-d)/72 for d in changes]
    u = r["uncertainty"]
    np.testing.assert_allclose([probs,min(loo),max(loo),*np.quantile(boot,[.025,.975]),100*values[-1]/78],
             [u["p"],*u["leave_pp"],*u["interval_pp"],r["macro_pp"]],atol=1e-10)


def recount(c,b,y,ids,s):
    h = []
    for i in ids:
        camera = [bool(c[i,v] and c[i,v]==y[i,v,1]) for v in range(2)]
        good = all(camera) and all(b[i,v] and b[i,v]==y[i,v,0] for v in range(2))
        swap = all(c[i,v] and b[i,v] and c[i,v]==y[i,v,0] and b[i,v]==y[i,v,1] for v in range(2))
        h.append([*camera,all(camera),sum(int(x==0) for x in c[i]),0 in c[i],
                  c[i,0]*c[i,1]<0,good,swap])
    cols = ("left","right","both","missing","incomplete","flipped","matched","swapped")
    same([s[key] for key in cols],np.array(h,int).reshape(-1,8).sum(0))


def events(c,b,y):
    matched = ((b==y[:,:,0])&(c==y[:,:,1])&(b!=0)&(c!=0)).all(1)
    swapped = ((b==y[:,:,1])&(c==y[:,:,0])&(b!=0)&(c!=0)).all(1)
    return matched.astype(int)-swapped


def pair(d,s):
    same([s["gain"],s["loss"],s["net"]],[(d>0).sum(),(d<0).sum(),d.sum()])


def audit(run,pin,old,path):
    score = run/"scored"
    bp = receipt(score,pin,code())["parent"]
    cp = receipt(run/"blind",bp,locked())["parent"]
    rows = recover(run/"panel",run/"capture",cp)
    roster = records(run/"panel")
    a = table(run/"blind/votes.npz")
    e = table(score/"evaluation.npz")
    r = json_at(score/"results.json")
    check_samples(roster,old,e)
    verify(rows,a,e)
    y = e["y"]
    z = np.empty((2,2,5,78,2),int)
    for k in range(2):
        for i in range(156):
            for j in range(2):
                f = a["scores"][:,j,k,i]
                z[k,j^(i%2),:,i//2,i%2] = [vote(t) if a["ids"][k,i] else 0 for t in f]
    same(z,e["z"])
    count = 0
    for k,key in enumerate(("center","largest")):
        p = r[key]
        b = a["pred"][k,:,1].reshape(78,2)
        c = a["pred"][k,:,0].reshape(78,2)
        d = events(c,b,y)
        pair(d,p["paired"])
        inference(d.tolist(),p["assignment"])
        body_ok = ((b==y[:,:,0])&(b!=0)).all(1)
        for group,v in p["three"].items():
            ids = [i for i in range(78) if group in buckets(i,e,k)]
            recount(c,b,y,ids,v)
            for j,name in enumerate(("same","other")):
                q = p[name]["sets"][group]
                same(q["n"],len(ids))
                same(q["body"],int(body_ok[ids].sum()))
                for method,cam in zip(NAMES,z[k,j],strict=True):
                    recount(cam,b,y,ids,q["methods"][method])
                require(q["change"]==check_pair(ids,z[k,j,4],z[k,j,0],y[:,:,1],body_ok),"pairs")
                count += 1
        for j,name in enumerate(("same","other")):
            stats = p[name]["tests"]
            ok = ((z[k,j]==y[:,:,1])&(z[k,j]!=0)).all(2)
            delta = ok[4].astype(int)-ok[0]
            same(stats["by_person"],ok.reshape(5,13,6).sum(2).T)
            inference(delta.tolist(),stats["augment"])
            inference((delta*body_ok).tolist(),stats["joint"])
            for method,cam in zip(NAMES,z[k,j],strict=True):
                pair(events(cam,b,y),stats["mapping"][method])
            if k==0 and j==1:
                failed = np.flatnonzero(~(ok[0]&ok[4]))
                same([u["clip"] for u in json_at(score/"failures.json")],[roster[i]["clip"] for i in failed])
    require(r["primary"]==r["center"]["other"]["tests"]["augment"] and count==48,"primary")
    out = dict(views=len(rows),choices=int(a["ids"].size),truth_values=int(y.size),
               routed=int(z.size),sets=count,method_counts=count*5+count//2,
               paired_tests=10,verified_failures=len(failed),discrepancies=0)
    dump(path,out)
    print(out)


if __name__=="__main__":
    run,pin,old,out = sys.argv[1:]
    audit(Path(run),pin,Path(old),Path(out))
