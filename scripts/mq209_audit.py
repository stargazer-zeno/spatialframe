"""Check MQ209 from raw outputs with independently implemented geometry.

python -B scripts/mq209_audit.py RUN SCORE_PIN MQ180 NEW_JSON
Rebuild joint signs, interventions, comparisons, and subject resampling.
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from mq209_score import code,locked,trained,TRAIN,receipt,table,same,dump,json_at,require

NAMES = ("geometry","direct","scalar","old","body_only","camera_only","swapped")


def inference(x,r):
    changes = [sum(x[t:t+21]) for t in range(0,273,21)]
    same(changes,r["per_subject"])
    same(sum(changes),r["total"])
    same(r["people"],[sum(np.sign(v)==s for v in changes) for s in (1,0,-1)])
    values = [sum(a*b for a,b in zip(changes,h,strict=True)) for h in product((-1,1),repeat=13)]
    probs = sum(abs(v)>=abs(values[-1]) for v in values)/8192
    rng = np.random.default_rng(20270102)
    boot = [100*sum(changes[i] for i in rng.integers(13,size=13))/273 for _ in range(10000)]
    loo = [100*(sum(changes)-d)/252 for d in changes]
    u = r["uncertainty"]
    np.testing.assert_allclose([probs,min(loo),max(loo),*np.quantile(boot,[.025,.975]),100*values[-1]/273],
             [u["p"],*u["leave_pp"],*u["interval_pp"],r["macro_pp"]],atol=1e-10)


def vote(v):
    return np.where(v>1e-7,1,np.where(v< -1e-7,-1,0))


def geometry(p):
    x,y,z = (p[:,3]-p[:,2]).T
    a,b,c = (p[:,5]-p[:,4]).T
    f = np.stack((y*c-z*b,z*a-x*c,x*b-y*a),1)
    scale = np.sqrt((f*f).sum(1))
    good = scale>1e-7
    n = np.where(good[:,None],f/np.where(good,scale,1)[:,None],0.)
    return p[:,1]-p[:,0],n,good


def body(d,n):
    return np.einsum("ij,ij->i",d,n)


def check_pose(p,truth,valid,y,r):
    d,n,ok = geometry(p)
    base,axis,_ = geometry(truth)
    count = ok&valid
    err = np.arctan2(np.linalg.norm(np.cross(n,axis),axis=1),body(n,axis))[count]*180/np.pi
    same([r["available"],r["angle_count"],r["obtuse"]],[valid.sum(),len(err),sum(err>90)])
    np.testing.assert_allclose([r["mean_degrees"],r["median_degrees"]],[err.mean(),np.median(err)])
    for key,q in (("original",body(d,n)),("true_axis",body(d,axis)),
                  ("true_displacement",body(base,n)),("both_true",body(base,axis))):
        v = np.where(valid,vote(q),0)
        passed = ((v!=0)&(v==y[:,:,0].ravel())).reshape(-1,2)
        same([r[key][x] for x in ("single","both","missing")],
             [passed.sum(),passed.all(1).sum(),(v==0).sum()])
    return np.column_stack((body(d,n),-d[:,2]))


def check_pair(a,b,r):
    same([r[k] for k in ("gain","loss","net","both","neither")],
         [(a&~b).sum(),(b&~a).sum(),int(a.sum())-int(b.sum()),(a&b).sum(),(~a&~b).sum()])


def group(z,y,r):
    same(len(y),r["n"])
    ok = ((z!=0)&(z==y))
    for i,key in enumerate(NAMES):
        v = r["methods"][key]
        same(v["all_four"],int(ok[i].all((1,2)).sum()))
        for j,name in enumerate(("body","camera")):
            col = ok[i,:,:,j]
            q = v[name]
            same([q["views"],q["correct"],q["missing"],q["incomplete"]],
                 [col.sum(),col.all(1).sum(),(z[i,:,:,j]==0).sum(),(z[i,:,:,j]==0).any(1).sum()])
            same(q["left_right"],col.sum(0))
            if i==0:
                check_pair(col,ok[1,:,:,j],r["single"][name])
                check_pair(col.all(1),ok[1,:,:,j].all(1),r["changes"][name])
    check_pair(ok[0].all((1,2)),ok[1].all((1,2)),r["changes"]["joint"])


def audit(run,pin,old,path):
    bp = receipt(run/"scored",pin,code())["parent"]
    model = receipt(run/"blind",bp,locked())["parent"]
    require(receipt(run/"train",model,trained())["parent"]==TRAIN,"chain")
    a = table(run/"blind/votes.npz")
    e = table(run/"scored/evaluation.npz")
    r = json_at(run/"scored/results.json")
    same(e["poses"][:2],a["q"])
    same(e["valid"][:2],a["good"])
    same(e["batch"],np.tile([65]*5+[130]*10+[78]*6,13))
    with np.load(old/"panel/fit.npz",allow_pickle=False) as f:
        same(f["subject"][e["rid"]],np.repeat(np.arange(13),21))
        target = f["targets"][e["rid"]][:,[0,2]]
    same(target,e["target"])
    y = vote(target[...,::-1])
    same(y,e["y"])
    strong = (np.abs(target).min((1,2))>=100)
    opposite = y[:,0,1]!=y[:,1,1]
    same(e["reverse"],strong&opposite)
    same(e["same"],strong&~opposite)
    same(e["other"],~strong)
    sets = dict(all=np.arange(273)>=0,reverse=e["reverse"],same=e["same"],other=e["other"],
                mq198=e["batch"]==65,mq205=e["batch"]==130,mq208=e["batch"]==78)
    for k,key in enumerate(("center","largest","projection")):
        v = r[key]
        valid = e["valid"][k]
        q = check_pose(e["poses"][k],e["truth"],valid,y,v["intervention"])
        joint,scalar = a["direct"][:,k] if k<2 else e["direct"]
        prev = a["old"][k] if k<2 else e["old"]
        raw = np.array([q,joint,scalar,prev,q[:,[0,0]],q[:,[1,1]],q[:,[1,0]]])
        z = np.where(valid[:,None],vote(raw),0).reshape(7,273,2,2)
        same(z,e["z"][:,k])
        for sub,mask in sets.items():
            group(z[:,mask],y[mask],v["sets"][sub])
        both = ((z==y)&(z!=0)).all(2)
        all_four = both.all(2)
        same(v["person"],all_four.reshape(7,13,21).sum(2).T)
        for label,col in (("joint",all_four),("body",both[:,:,0]),("camera",both[:,:,1])):
            inference((col[0].astype(int)-col[1]).tolist(),v["tests"][label])
        for label,i,j in (("direct_minus_scalar",1,2),("direct_minus_old",1,3),("geometry_minus_old",0,3)):
            inference((all_four[i].astype(int)-all_four[j]).tolist(),v["tests"][label])
    require(r["primary"]==r["center"]["tests"]["joint"],"primary")
    result = dict(reference=int(y.size),directions=int(e["z"].size),methods=len(NAMES),
                  group_method_counts=len(NAMES)*len(sets)*3,comparisons=18,
                  intervention_routes=3,discrepancies=0)
    print(result)
    dump(path,result)


if __name__=="__main__":
    run,pin,old,path = sys.argv[1:]
    audit(Path(run),pin,Path(old),Path(path))
