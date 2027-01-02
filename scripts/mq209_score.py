"""Replay MQ209 on CPU and score the original locked outputs.

python -B scripts/mq209_score.py MQ81 MQ172 MQ180 MQ197 MQ198 MQ205 MQ208 RUN LOCK_PIN OUTPUT
Read camera targets and reference projections only after the prediction check.
"""
from pathlib import Path
import sys
import numpy as np
import mq198_score
import mq205_score
import mq208_score
from mq188_media import json_at
from mq209_lock import (receipt,trained,TRAIN,code as locked,prepare_inputs,forward,
                        table,sign,require,same,routes,PINS,PRIOR,params,cpu,sources,dump,seal)
from mq209_data import training,values
from mq209_train import schedule,read,name
from mq209_stats import report

EVAL = ("2fabddaebfea95f8955f7a0ee415c96256f388e3c78dc83a01df3cdb2ece075b",
        "58dc89d3cf754e19dbe25881428ad01181f9b7a011372e444cdb13f84e503603",
        "678f50bb62668dc9d9b0c88e3f8531530b094f72e586ce984ebaa6001e462d58")
EVALUATORS = (mq198_score,mq205_score,mq208_score)


def code():
    return locked()+list(EVAL)+sources("198_score","205_score","208_score","180_stats",
                         "205_stats","209_stats","209_score")


def verify(t,folders,old,prior,run,pin):
    fit = run/"train"
    parent = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(fit,parent,trained())["parent"]==TRAIN,"model")
    a = table(run/"blind/votes.npz")
    z,reasons = prepare_inputs(folders,old,prior)
    require(json_at(run/"blind/reasons.json")==reasons,"selection")
    for k,v in z.items():
        same(a[k],v)
    same(routes(a["q"],a["direct"],a["old"],a["good"]),a["pred"])
    q,d = forward(t,fit,a["x"],a["who"],"cpu")
    for x,y in ((q,a["q"]),(d,a["direct"])):
        np.testing.assert_allclose(x,y,rtol=1e-4,atol=1e-5)
    same(routes(q,d,a["old"],a["good"]),a["pred"])
    return a,dict(joint_gap=float(abs(q-a["q"]).max()),scalar_gap=float(abs(d-a["direct"]).max()),
                  signals=int(a["pred"].size),discrepancies=0)


def reference(folders,a,src,old):
    rows,truth = [],[]
    for folder,pin,bp,mod,reader in zip(folders,EVAL,PINS,PRIOR,EVALUATORS,strict=True):
        require(receipt(folder/"scored",pin,reader.code())["parent"]==bp,"evaluation")
        e = table(folder/"scored/evaluation.npz")
        rid = e["rid"]
        roster = mod.records(folder/"panel")
        for key in ("clip","frame"):
            same(src[key][rid],[r[key] for r in roster])
        same(src["ids"][rid],e["ids"])
        rows.append(rid)
        truth.append(e["target"])
    rid = np.concatenate(rows)[a["order"]]
    target = np.concatenate(truth)[a["order"]]
    require(len(np.unique(rid))==273 and target.shape==(273,2,2),"references")
    same(src["ids"][rid].repeat(2),a["who"])
    with np.load(old/"panel/fit.npz",allow_pickle=False) as raw:
        same(raw["targets"][rid][:,[0,2]],target)
    y = sign(target[...,[1,0]])
    q = src["joints"][rid][:,[0,2]].reshape(546,10,3)
    same(sign(values(q)).reshape(273,2,2),y)
    x = src["x"][rid][:,[0,2]].reshape(546,16)
    return rid,target,y,q,x


def score(knee,torso,old,prior,past,cross,holdout,run,pin,out):
    import torch as t
    t.set_num_threads(1)
    folders = (past,cross,holdout)
    a,check = verify(t,folders,old,prior,run,pin)
    src = training(knee,torso,old)
    for h in range(13):
        _,key = schedule(t,src["ids"].repeat(3),h)
        for step in (0,256,512):
            state = read(t,name(run/"train",h,step))
            require(state["meta"]["draw"]==key and state["meta"]["held"]==h
                    and state["meta"]["step"]==step,"replay schedule")
    rid,target,y,truth,x = reference(folders,a,src,old)
    q,d = forward(t,run/"train",x,a["who"],"cpu")
    old_score = cpu(x,a["who"],params(old,prior))[...,[1,0]]
    p = routes(q,d,old_score,np.ones(546,bool))
    z = np.concatenate((a["pred"],p[:,None]),1).reshape(7,3,273,2,2)
    poses = np.concatenate((a["q"],q[None]))
    valid = np.vstack((a["good"],np.ones(546,bool)))
    parts = mq205_score.groups(target)
    r = report(z,poses,truth,valid,y,a["batch"],parts)
    r["check"] = check
    out.mkdir()
    dump(out/"results.json",r)
    np.savez(out/"evaluation.npz",rid=rid,target=target,y=y,truth=truth,x=x,z=z,
             poses=poses,valid=valid,direct=d,old=old_score,batch=a["batch"],**parts)
    print("primary",r["primary"])
    print("replay",check)
    for route in ("center","largest","projection"):
        v = r[route]
        for key in ("all","reverse","same"):
            g = v["sets"][key]
            print(route,key,g["n"],[(u["all_four"],u["body"]["correct"],u["camera"]["correct"])
                                   for u in g["methods"].values()])
        print(route,v["intervention"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    *paths,pin,out = sys.argv[1:]
    score(*map(Path,paths),pin,Path(out))
