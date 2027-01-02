"""Recount MQ211 using raw outputs, independent vector math and exact sign flips.

python -B scripts/mq211_audit.py MQ209 RUN SCORE_PIN NEW_JSON
Check the original held-out subjects, all signed predictions and eight-item wins.
"""
import sys
from pathlib import Path
import numpy as np
from mq209_audit import vote,geometry,body,inference,check_pair,json_at
from mq211_score import (code,locked,trained,TRAIN,receipt,table,same,dump,require,
                         SCORED,evaluated,BLIND,inputs)

NAMES = ("transfer","copy","ankle_direct","trained_direct","trained_scalar","trained_geometry")


def relations(p):
    d,n,_ = geometry(p)
    def read(v):
        return np.column_stack([body(v,n),-v[:,2]])
    return read(d),read(p[:,9]-p[:,8])


def check_switch(g,x,y,a,b):
    for label,mask in (("same",a*b>0),("reverse",a*b<0),("tie",a*b==0)):
        summary = g[label]
        u,v,f,h = (r[mask] for r in (x,y,a,b))
        valid = (u!=0)&(v!=0)
        both = (u==f)&(v==h)&valid
        neither = (u!=f)&(v!=h)&valid
        same([summary[k] for k in ("n","right","wrong","only_ankle","only_knee","missing",
                                    "changed","knee_right","copied_right")],
             [len(u),both.sum(),neither.sum(),((u==f)&valid).sum()-both.sum(),
              ((v==h)&valid).sum()-both.sum(),(~valid).sum(),((u!=v)&valid).sum(),
              ((v==h)&(v!=0)).sum(),((u==h)&(u!=0)).sum()])


def check_method(p,ankle,y,a,batch,r):
    ok = (p==y)&(p!=0)
    passed = ok.all((1,2))
    eight = passed&((ankle==a)&(ankle!=0)).all((1,2))
    same([r["missing"],r["incomplete"],r["all_four"],r["eight"]],
         [(p==0).sum(),(p==0).any((1,2)).sum(),passed.sum(),eight.sum()])
    same(r["subjects"],[sum(block) for block in np.split(passed,13)])
    same(r["batches"],[passed[batch==n].sum() for n in (65,130,78)])
    for j,k in enumerate(("body","camera")):
        col = r[k]
        flags = ok[:,:,j]
        same([col["views"],col["correct"],col["missing"],col["incomplete"]],
             [flags.sum(),flags.all(1).sum(),(p[:,:,j]==0).sum(),(p[:,:,j]==0).any(1).sum()])
        same(col["left_right"],flags.sum(0))
        check_switch(r["switch"][k],ankle[:,:,j],p[:,:,j],a[:,:,j],y[:,:,j])
    return passed,eight,ok.all(1)


def audit(base,run,pin,out):
    bp = receipt(run/"scored",pin,code())["parent"]
    tp = receipt(run/"blind",bp,locked())["parent"]
    require(receipt(run/"train",tp,trained())["parent"]==TRAIN,"specialist")
    source = inputs(base)
    require(receipt(base/"scored",SCORED,evaluated())["parent"]==BLIND,"held-out source")
    old = table(base/"scored/evaluation.npz")
    blind = table(run/"blind/votes.npz")
    data = table(run/"scored/evaluation.npz")
    report = json_at(run/"scored/results.json")
    same(data["rid"],old["rid"])
    same(data["batch"],old["batch"])
    same(source["who"],np.repeat(np.arange(13),42))
    same(blind["q"],old["poses"][:2])
    same(blind["d"],source["direct"])
    same(blind["pred"],data["z"][:,:2].reshape(6,2,546,2))
    a,y = [vote(v).reshape(273,2,2) for v in relations(old["truth"])]
    same(a,old["y"])
    same(a,data["ankle"])
    same(y,data["knee"])
    checks = 0
    for k,route in enumerate(("center","largest","projection")):
        r = report[route]
        ad,td = relations(old["poses"][k])
        dd = blind["d"][:,k] if k<2 else old["direct"]
        sd = blind["s"][:,k] if k<2 else data["projection_scores"]
        _,kg = relations(blind["p"][k] if k<2 else data["projection_pose"])
        signed = vote(np.stack([td,ad,dd[0],sd[0],sd[1],kg]))
        z = np.where(old["valid"][k,:,None],signed,0).reshape(6,273,2,2)
        same(z,data["z"][:,k])
        same(z[1:3],old["z"][:2,k])
        same(r["ankle_four"],((z[1]==a)&(z[1]!=0)).all((1,2)).sum())
        values = [check_method(p,z[1],y,a,data["batch"],r["methods"][key])
                  for key,p in zip(NAMES,z,strict=True)]
        comparisons = [(key,values[0][0],values[i][0]) for i,key in enumerate(NAMES) if i]
        comparisons.append(("eight",values[0][1],values[1][1]))
        comparisons.extend((key,values[0][2][:,j],values[1][2][:,j])
                           for j,key in enumerate(("body","camera")))
        for key,left,right in comparisons:
            check_pair(left,right,r["changes"][key])
            inference((left.astype(int)-right).tolist(),r["tests"][key])
            checks += 1
    require(report["primary"]==report["center"]["tests"]["copy"],"primary")
    result = dict(axes=int(a.size+y.size),directions=int(data["z"].size),
                  comparisons=checks,methods=len(NAMES),routes=3,switch_tables=36,discrepancies=0)
    print(result)
    dump(out,result)


if __name__=="__main__":
    base,run,pin,out = sys.argv[1:]
    audit(Path(base),Path(run),pin,Path(out))
