"""Reconstruct the locked MQ212 votes, then open the reference records.

python -B scripts/mq211_score.py MQ81 MQ172 MQ180 MQ209 MQ211 RUN LOCK_PIN NEW_DIR
Both held-out cameras must retain their original row and subject identities.
"""
from pathlib import Path
import sys
import numpy as np
from mq209_score import code as evaluated
from mq209_train import schedule
from mq211_score import code as checked,reference,BLIND
from mq212_data import training,targets,JOINT
from mq212_lock import (require,same,prior,trained,TRAIN,receipt,code as locked,table,
                        read,name,forward,routes,sign,sources,seal,dump,NAMES)
from mq212_stats import describe,ROUTES

JOINT_SCORE = "4299e9d544173e4360cdb71111b5ecb824506d1465c5f6fc14e76f4a822aefe3"


def code():
    return locked()+checked()+[JOINT_SCORE]+sources("212_stats","212_score")


def verify(t,base,joint,run,pin):
    parent = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(run/"train",parent,trained())["parent"]==TRAIN,"queries")
    a,b = prior(base,joint)
    r = table(run/"blind/votes.npz")
    for k in ("batch","good"):
        same(a[k],r[k])
    rest = a["pred"][0],b,a["good"]
    same(routes(r["p"],r["s"],*rest),r["pred"])
    p,s = forward(t,run/"train",a["x"],a["who"],"cpu")
    same(routes(p,s,*rest),r["pred"])
    gaps = {}
    for key,y in (("p",p),("s",s)):
        np.testing.assert_allclose(r[key],y,rtol=1e-4,atol=1e-5)
        gaps[key] = float(abs(y-r[key]).max())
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
                    m["code"]==trained() and m["task"]=="queries","schedule")
    require(receipt(joint/"scored",JOINT_SCORE,checked())["parent"]==JOINT,"old knees")
    j = table(joint/"scored/evaluation.npz")
    ref,k,ankle = reference(base,a,dict(src,y=src["y"][...,[3,2]]))
    same(j["rid"],ref["rid"])
    same(j["ankle"],ankle)
    same(j["knee"],k)
    y = sign(targets(ref["truth"])).reshape(273,2,4)
    same(y,np.concatenate((ankle,k[...,::-1]),axis=-1))
    p,s = forward(t,run/"train",ref["x"],a["who"],"cpu")
    proj = routes(p,s,ref["z"][0,2].reshape(546,2),j["z"][:,2].reshape(6,546,2),ref["valid"][2])
    z = np.concatenate((r["pred"],proj[:,None]),1).reshape(len(NAMES),3,273,2,4)
    same(z[7,:,:,:,:2],ref["z"][0])
    same(z[6:,:,:,:,2:],j["z"][[0,1,3,4],...,::-1])
    result = describe(z,y,a["batch"])
    result["check"] = check
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",rid=ref["rid"],y=y,z=z,
             projection_pose=p,projection_scores=s,batch=a["batch"])
    for key in ROUTES:
        print(key,[(k,m["KB"]["both"],m["eight"]) for k,m in result[key]["methods"].items()])
    print(result["center"]["changes"])
    print(result["primary"])
    print(check)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    *paths,pin,out = sys.argv[1:]
    score(*map(Path,paths),pin,Path(out))
