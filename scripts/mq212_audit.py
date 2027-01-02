"""Rebuild MQ212 signs, paired tests and switch tables independently.

python -B scripts/mq212_audit.py MQ209 MQ211 RUN SCORE_PIN NEW_JSON
"""
import sys
from pathlib import Path
import numpy as np
from mq209_audit import vote,inference,check_pair,json_at
from mq211_audit import relations,check_switch,SCORED,evaluated,BLIND
from mq212_score import (code,locked,trained,TRAIN,receipt,table,same,dump,require,
                         JOINT_SCORE,JOINT,checked,prior)

NAMES = ("geometry","direct","copy","add","full_geometry","full_direct",
         "old_transfer","old_copy","specialist","scalar")


def analytic(q):
    a,b = relations(q)
    return np.column_stack([a,b[:,1],b[:,0]])


def recount(p,y,anchor,batch,r):
    ok = (p!=0)&(p==y)
    two = ok.all(1)
    both = two[:,3]
    eight = two.all(1)
    same([r["missing"],r["eight"],r["knee_four"],r["both_body"]],
         [(p==0).sum(),eight.sum(),(two[:,2]&both).sum(),(two[:,0]&both).sum()])
    same(r["subjects"],[sum(block) for block in np.split(both,13)])
    same(r["batches"],[both[batch==n].sum() for n in (65,130,78)])
    for i,key in enumerate(("AB","AC","KC","KB")):
        m = r[key]
        same([m["views"],m["both"],m["missing"]],
             [ok[:,:,i].sum(),two[:,i].sum(),(p[:,:,i]==0).sum()])
    for i,axis in enumerate(("body","camera")):
        check_switch(r["switch"][axis],anchor[:,:,i],p[:,:,3-i],y[:,:,i],y[:,:,3-i])
    return both,eight


def audit(base,joint,run,pin,out):
    bp = receipt(run/"scored",pin,code())["parent"]
    tp = receipt(run/"blind",bp,locked())["parent"]
    require(receipt(run/"train",tp,trained())["parent"]==TRAIN,"queries")
    source,_ = prior(base,joint)
    require(receipt(base/"scored",SCORED,evaluated())["parent"]==BLIND,"ankle")
    require(receipt(joint/"scored",JOINT_SCORE,checked())["parent"]==JOINT,"knee")
    old = table(base/"scored/evaluation.npz")
    previous = table(joint/"scored/evaluation.npz")
    blind = table(run/"blind/votes.npz")
    data = table(run/"scored/evaluation.npz")
    report = json_at(run/"scored/results.json")
    same(data["rid"],old["rid"])
    same(data["rid"],previous["rid"])
    same(data["batch"],old["batch"])
    same(source["who"],np.repeat(np.arange(13),42))
    same(blind["pred"],data["z"][:,:2].reshape(10,2,546,4))
    y = vote(analytic(old["truth"])).reshape(273,2,4)
    same(data["y"],y)
    checks = 0
    for k,route in enumerate(("center","largest","projection")):
        r = report[route]
        a,f = blind["s"][:,k] if k<2 else data["projection_scores"]
        u,v = blind["p"][:,k] if k<2 else data["projection_pose"]
        add = a.copy()
        add[:,3] = a[:,0]+a[:,2]-a[:,1]
        raw = [analytic(u),a,a[:,[0,1,2,0]],add,analytic(v),f]
        anchor = old["z"][0,k]
        for i in (0,1,3,4):
            knee = previous["z"][i,k].reshape(546,2)
            raw.append(np.column_stack([anchor.reshape(546,2),knee[:,1],knee[:,0]]))
        z = np.where(old["valid"][k,:,None],vote(np.stack(raw)),0).reshape(10,273,2,4)
        same(z,data["z"][:,k])
        scores = [recount(p,y,anchor,data["batch"],r["methods"][key])
                  for key,p in zip(NAMES,z,strict=True)]
        pairs = [(key,scores[0][0],scores[i][0]) for i,key in enumerate(NAMES) if i]
        pairs.append(("eight",scores[0][1],scores[1][1]))
        for key,left,right in pairs:
            check_pair(left,right,r["changes"][key])
            inference((left.astype(int)-right).tolist(),r["tests"][key])
            checks += 1
    require(report["primary"]==report["center"]["tests"]["direct"],"primary")
    result = dict(axes=int(y.size),directions=int(data["z"].size),comparisons=checks,
                  methods=len(NAMES),routes=3,switch_tables=60,discrepancies=0)
    print(result)
    dump(out,result)


if __name__=="__main__":
    base,joint,run,pin,out = sys.argv[1:]
    audit(Path(base),Path(joint),Path(run),pin,Path(out))
