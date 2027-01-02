"""Rebuild MQ213 signs, paired tests and switch tables independently.

python -B scripts/mq213_audit.py MQ209 MQ212 RUN SCORE_PIN NEW_JSON
For label-free symmetry diagnostics use --mirror MQ209 MQ212 RUN BLIND_PIN NEW_DIR cpu|cuda
"""
import sys
from pathlib import Path
import numpy as np
from mq209_audit import vote,inference,check_pair,json_at
from mq211_audit import relations,check_switch,SCORED,evaluated,BLIND
from mq213_score import (code,locked,trained,TRAIN,receipt,table,same,dump,require,
                         JOINT_SCORE,JOINT,checked,prior,seal,sources)

NAMES = ("switch","copy","direct","specialist","scalar","conditioned","geometry")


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
    require(receipt(run/"train",tp,trained())["parent"]==TRAIN,"switch")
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
    same(blind["pred"],data["z"][:,:2].reshape(7,2,546,4))
    y = vote(analytic(old["truth"])).reshape(273,2,4)
    same(data["y"],y)
    checks = 0
    for k,route in enumerate(("center","largest","projection")):
        r = report[route]
        a,f = blind["s"][:,k] if k<2 else data["projection_scores"]
        anchor = old["z"][0,k]
        ankle = anchor.reshape(546,2)
        predictions = [ankle*(1-2*(a>0)),ankle,2*(f>0)-1]
        for i in (8,9,5,4):
            predictions.append(previous["z"][i,k].reshape(546,4)[:,[3,2]])
        raw = [np.column_stack([ankle,q[:,1],q[:,0]]) for q in predictions]
        z = np.where(old["valid"][k,:,None],np.stack(raw),0).reshape(7,273,2,4)
        same(z,data["z"][:,k])
        scores = [recount(p,y,anchor,data["batch"],r["methods"][key])
                  for key,p in zip(NAMES,z,strict=True)]
        pairs = [(key,scores[0][0],scores[i][0]) for i,key in enumerate(NAMES) if i]
        pairs.append(("eight",scores[0][1],scores[1][1]))
        for key,left,right in pairs:
            check_pair(left,right,r["changes"][key])
            inference((left.astype(int)-right).tolist(),r["tests"][key])
            checks += 1
    require(report["primary"]==report["center"]["tests"]["copy"],"primary")
    result = dict(axes=int(y.size),directions=int(data["z"].size),comparisons=checks,
                  methods=len(NAMES),routes=3,switch_tables=42,discrepancies=0)
    print(result)
    dump(out,result)


def reflected(x):
    """Reflect image x and exchange left/right slots within all four joint pairs."""
    points = x.reshape(*x.shape[:-1],4,2,2)
    return (points[...,::-1,:]*np.array([-1.,1.])).reshape(x.shape)


def mirror(base,joint,run,pin,out,device):
    import torch as t
    from mq213_lock import forward
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32 = False
    if device=="cuda":
        require(t.cuda.device_count()==1,"device")
        free,total = t.cuda.mem_get_info()
        require(free>=4*2**30,"reserve")
        t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    tp = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(run/"train",tp,trained())["parent"]==TRAIN,"switch")
    a,_ = prior(base,joint)
    same(a["good"],np.ones((2,546),bool))
    x = reflected(a["x"])
    same(reflected(x),a["x"])
    original = table(run/"blind/votes.npz")["s"]
    result = forward(t,run/"train",x,a["who"],device)
    # Both signed directions should reverse, so their inequality is invariant.
    expect = original>0
    expect[1] = ~expect[1]
    mismatch = ((result>0)!=expect).sum(2)
    out.mkdir()
    np.savez(out/"scores.npz",logits=result)
    summary = dict(inputs=546,selectors=["center","largest"],axes=["body","camera"],
                   switch_changes=mismatch[0].tolist(),direct_unchanged=mismatch[1].tolist(),
                   switch_positive=(original[0]>0).sum(1).tolist(),
                   reflected_positive=(result[0]>0).sum(1).tolist())
    print(summary)
    dump(out/"reflection.json",summary)
    seal(out,locked()+["reflection"]+sources("213_audit"),parent=pin)


if __name__=="__main__":
    if sys.argv[1]=="--mirror":
        base,joint,run,pin,out,device = sys.argv[2:]
        mirror(Path(base),Path(joint),Path(run),pin,Path(out),device)
        sys.exit(0)
    base,joint,run,pin,out = sys.argv[1:]
    audit(Path(base),Path(joint),Path(run),pin,Path(out))
