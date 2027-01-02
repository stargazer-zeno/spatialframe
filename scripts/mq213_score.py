"""Reconstruct the locked MQ213 votes, then open the reference records.

python -B scripts/mq213_score.py MQ81 MQ172 MQ180 MQ209 MQ212 RUN LOCK_PIN NEW_DIR
Both held-out cameras must retain their original row and subject identities.
"""
from pathlib import Path
import sys
import numpy as np
from mq209_score import code as evaluated
from mq209_train import schedule
from mq211_score import reference
from mq212_score import code as checked
from mq212_data import targets
from mq213_data import training,JOINT
from mq213_lock import (require,same,prior,trained,TRAIN,receipt,code as locked,table,
                        read,name,forward,routes,sign,sources,seal,dump,NAMES)
from mq213_stats import describe,ROUTES

JOINT_SCORE = "cd07937d959b3e9b8da405e72fb25e3e01a3968739426f984bc6a7223f2ca8f9"


def code():
    return locked()+checked()+[JOINT_SCORE]+sources("213_stats","213_score")


def verify(t,base,joint,run,pin):
    parent = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(run/"train",parent,trained())["parent"]==TRAIN,"switch")
    a,b = prior(base,joint)
    r = table(run/"blind/votes.npz")
    for k in ("batch","good"):
        same(a[k],r[k])
    rest = a["pred"][0],b,a["good"]
    same(routes(r["s"],*rest),r["pred"])
    s = forward(t,run/"train",a["x"],a["who"],"cpu")
    same(routes(s,*rest),r["pred"])
    np.testing.assert_allclose(r["s"],s,rtol=1e-4,atol=1e-5)
    gaps = dict(logits=float(abs(s-r["s"]).max()))
    return a,r,dict(gaps=gaps,signals=int(r["pred"].size),different=0)


def score(knee,torso,old,base,joint,run,pin,out):
    import torch as t
    t.set_num_threads(1)
    a,r,check = verify(t,base,joint,run,pin)
    src = training(knee,torso,old)
    for h in range(13):
        _,key = schedule(t,src["ids"].repeat(3),h)
        for step in (0,256,512):
            m = read(t,name(run/"train",h,step))["meta"]
            require(m["draw"]==key and m["held"]==h and m["step"]==step and
                    m["code"]==trained() and m["task"]=="switch","schedule")
    require(receipt(joint/"scored",JOINT_SCORE,checked())["parent"]==JOINT,"old knees")
    j = table(joint/"scored/evaluation.npz")
    ref,k,ankle = reference(base,a,dict(src,y=src["y"][...,2:]))
    same(j["rid"],ref["rid"])
    same(j["y"][...,:2],ankle)
    same(j["y"][...,[3,2]],k)
    y = sign(targets(ref["truth"])).reshape(273,2,4)
    same(y,np.concatenate((ankle,k[...,::-1]),axis=-1))
    s = forward(t,run/"train",ref["x"],a["who"],"cpu")
    proj = routes(s,ref["z"][0,2].reshape(546,2),j["z"][:,2].reshape(10,546,4),ref["valid"][2])
    z = np.concatenate((r["pred"],proj[:,None]),1).reshape(len(NAMES),3,273,2,4)
    same(z[1,:,:,:,:2],ref["z"][0])
    same(z[3:,:,:,:,2:],j["z"][[8,9,5,4],...,2:])
    result = describe(z,y,a["batch"])
    result["check"] = check
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",rid=ref["rid"],y=y,z=z,
             projection_scores=s,batch=a["batch"])
    for key in ROUTES:
        print(key,[(k,m["KB"]["both"],m["eight"]) for k,m in result[key]["methods"].items()])
    print(result["center"]["changes"])
    print(result["primary"])
    print(check)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    *paths,pin,out = sys.argv[1:]
    score(*map(Path,paths),pin,Path(out))
