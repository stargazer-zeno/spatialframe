"""Reconstruct the locked MQ211 votes, then open the reference records.

python -B scripts/mq211_score.py MQ81 MQ172 MQ180 MQ209 RUN LOCK_PIN NEW_DIR
Both held-out cameras must retain their original row and subject identities.
"""
from pathlib import Path
import sys
import numpy as np
from mq209_score import code as evaluated
from mq209_train import schedule
from mq211_data import knees,training,values,BLIND
from mq211_lock import (require,same,inputs,trained,TRAIN,receipt,code as locked,table,
                        read,name,forward,original,routes,sign,sources,seal,dump,NAMES)
from mq211_stats import describe,ROUTES

SCORED = "1110ffba25a09adb1b5d919a1cdfceecffd1328e82064ba11f0e1c3a72638e3e"


def code():
    return locked()+[SCORED]+sources("209_stats","209_score","205_stats","180_stats",
                                    "211_stats","211_score")


def verify(t,base,run,pin):
    parent = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(run/"train",parent,trained())["parent"]==TRAIN,"specialist")
    a = inputs(base)
    r = table(run/"blind/votes.npz")
    for k in ("batch","good","q"):
        same(a[k],r[k])
    same(a["direct"],r["d"])
    same(routes(r["q"],r["d"],r["p"],r["s"],r["good"]),r["pred"])
    q,d = original(t,base/"train",a["x"],a["who"],"cpu")
    p,s = forward(t,run/"train",a["x"],a["who"],"cpu")
    same(routes(q,d,p,s,a["good"]),r["pred"])
    gaps = {}
    for key,y in zip(("q","d","p","s"),(q,d,p,s),strict=True):
        np.testing.assert_allclose(r[key],y,rtol=1e-4,atol=1e-5)
        gaps[key] = float(abs(y-r[key]).max())
    return a,r,dict(gaps=gaps,signals=int(r["pred"].size),different=0)


def reference(base,a,src):
    require(receipt(base/"scored",SCORED,evaluated())["parent"]==BLIND,"source")
    old = table(base/"scored/evaluation.npz")
    rows = old["rid"]
    require(len(rows)==len(set(rows))==273,"timestamps")
    same(a["batch"],old["batch"])
    same(a["who"],src["ids"][rows].repeat(2))
    truth = src["joints"][rows][:,[0,2]].reshape(546,10,3)
    x = src["x"][rows][:,[0,2]].reshape(546,16)
    same(truth,old["truth"])
    same(x,old["x"])
    ankle = sign(values(truth)).reshape(273,2,2)
    same(ankle,old["y"])
    y = sign(knees(truth)).reshape(273,2,2)
    same(y,sign(src["y"][rows][:,[0,2]]))
    return old,y,ankle


def score(knee,torso,old,base,run,pin,out):
    import torch as t
    t.set_num_threads(1)
    a,r,check = verify(t,base,run,pin)
    src = training(knee,torso,old)
    for h in range(13):
        _,key = schedule(t,src["ids"].repeat(3),h)
        for step in (0,256,512):
            m = read(t,name(run/"train",h,step))["meta"]
            require(m["draw"]==key and m["held"]==h and m["step"]==step and
                    m["code"]==trained() and m["task"]=="knees","schedule")
    ref,y,ankle = reference(base,a,src)
    p,s = forward(t,run/"train",ref["x"],a["who"],"cpu")
    proj = routes(ref["poses"][2],ref["direct"],p,s,ref["valid"][2])
    z = np.concatenate((r["pred"],proj[:,None]),1).reshape(len(NAMES),3,273,2,2)
    same(z[1:3],ref["z"][:2])
    result = describe(z,y,ankle,a["batch"])
    result["check"] = check
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",rid=ref["rid"],ankle=ankle,knee=y,z=z,
             projection_pose=p,projection_scores=s,batch=a["batch"])
    for key in ROUTES:
        print(key,[(k,m["all_four"],m["eight"]) for k,m in result[key]["methods"].items()])
    print(result["center"]["changes"])
    print(result["primary"])
    print(check)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    *paths,pin,out = sys.argv[1:]
    score(*map(Path,paths),pin,Path(out))
