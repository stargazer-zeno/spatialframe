"""Check the MQ210 forward pass and seal decisions without historical hits.

python -B scripts/mq210_check.py MQ181 MQ209_TRAIN APPLY APPLY_PIN NEW_DIR
Checks every fold on CPU, then applies one anatomical polarity and Full fallback.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq150_data import array
from mq180_data import same, require, sign, receipt, dump
from mq181_data import TAGS
from mq181_check import METHODS as OLD, restore, actions
from mq193_fit import sources, seal
from mq195_check import archive, BLIND, code as archived
from mq209_data import axes, values
from mq210_apply import NEW, PHOTO, inputs, forward, compare, code as applied

METHODS = NEW+("B","C")
NAMES = METHODS+("Full",)
PAIRS = tuple((u+s,v+s) for s in ("B","C")
              for u,v in (("D",""),("G","D"),("D","S"),("S",""),("G",""))) + (
              ("DB","DC"),("GB","GC"),("SB","SC"),("B","C"),("DB","Full"),("B","Full"))


def code():
    return applied()+archived()+sources("210_check")


def new_votes(raw,q,valid,pol):
    n = len(valid)
    require(raw.shape==(13,n,6) and q.shape==(13,n,10,3) and valid.dtype==bool and
            valid.shape==pol.shape==(n,) and (abs(pol)==1).all(),"pose labels")
    same(raw[:,:,4:],values(q))
    use = axes(q)[2].all(0)
    tools = sign(raw.mean(0))*pol[:,None]*valid[:,None]
    tools[~use,4] = 0
    return tools


def paired(d,old,prior,raw,joints,x,q):
    ix,keep = d["main"],d["ok"]
    require(len(ix)==len(set(ix))==(18 if q else 67) and len(d["votes"])==(61 if q else 67)
            and len(set(d["group"][ix]))==(13 if q else 54),"panel")
    same(d["votes"],d["answer"][:,0])
    for key in ("ids","sha"):
        same(d[key],old[key])
    same(actions(d,prior),old["tools"])
    same(restore(d["votes"],ix,old["tools"]),old["answer"])
    hip = d["uv"][:,2:4].mean(1)
    scale = np.linalg.norm(d["uv"][:,:2].mean(1)-hip,axis=1)
    np.testing.assert_allclose((d["uv"][keep]-hip[keep,None])/scale[keep,None,None],
                               x[keep].reshape(-1,8,2),atol=1e-12,rtol=1e-12)
    same(x[~keep],0.)
    new = new_votes(raw,joints,keep,d["pol"])
    orig = np.stack((prior[:,:,2,1],prior[:,:,1,0]),2)
    prior_votes = sign(orig.mean(0))*d["pol"][:,None]*keep[:,None]
    tools = np.column_stack((new,prior_votes))
    answer = np.concatenate([restore(d["votes"],ix,tools),d["votes"][:,None]],axis=1)
    for k in ("B","C"):
        same(tools[:,METHODS.index(k)],old["tools"][:,OLD.index(k)])
        same(answer[:,NAMES.index(k)],old["answer"][:,OLD.index(k)])
    return tools,answer,orig


def bounds(tools,answers,groups):
    n = len(groups)
    require(n>0 and answers.shape==(n,len(NAMES),3) and tools.shape==(n,len(METHODS)),
            "aligned scope")
    bounds = {}
    for name,base in PAIRS:
        i,j = NAMES.index(name),NAMES.index(base)
        diff = answers[:,i]!=answers[:,j]
        bounds[name+"-"+base] = dict(changed=diff.sum(0).tolist(),
            max_pp=(100*diff.mean(0)).tolist(),groups=[len(set(groups[m])) for m in diff.T])
    return dict(n=n,groups=len(set(groups)),actions=(tools!=0).sum(0).tolist(),bounds=bounds)


def blind(base,fit,folder,pin,out):
    import torch as t
    t.set_num_threads(1)
    archive(base)
    require(receipt(folder,pin,applied())["parent"]==PHOTO,"pose source")
    x = inputs(base/"panel",fit)
    prior = array(base/"apply/margins.npz")["batch"]
    pred = array(folder/"margins.npz")
    batch = pred["joints"],pred["batch"]
    reference = forward(t,fit,x,"cpu")
    result = dict(cpu_batch=compare(reference,batch),
                  cpu_single=compare(reference,(pred["single_joints"],pred["single"])),
                  order=NAMES,panels={})
    print(result["cpu_batch"],result["cpu_single"])
    out.mkdir()
    for q,(tag,s) in enumerate(zip(TAGS,(slice(0,67),slice(67,85)),strict=True)):
        d,old = [array(base/k/(tag+".npz")) for k in ("panel","blind")]
        joints,raw = batch[0][:,s],batch[1][:,s]
        tools,answer,orig = paired(d,old,prior[:,s],raw,joints,x[s],q)
        np.savez(out/(tag+".npz"),answer=answer,tools=tools,ids=d["ids"],sha=d["sha"])
        ix = d["main"]
        v = np.concatenate((raw,orig),2)
        stable = (sign(v)==sign(v.mean(0))[None]).all(0)&(tools!=0)
        rec = dict(invalid=int((~d["ok"]).sum()),invalid_axis=int((~axes(joints)[2].all(0)).sum()),
                   unanimous=stable.sum(0).tolist())
        for label,use in (("eligible",np.ones(len(ix),bool)),("unlinked",d["unlinked"])):
            if label=="unlinked" and not q:
                continue
            if label=="unlinked":
                require(use.dtype==bool and use.sum()==8,"unlinked")
            rec[label] = bounds(tools[use],answer[ix[use]],d["group"][ix[use]])
            print(tag,label,rec[label]["bounds"]["DB-B"])
        result["panels"][tag] = rec
    dump(out/"recount.json",result)
    seal(out,code(),pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("base","fit","folder","pin","out"):
        p.add_argument(key,type=str if key=="pin" else Path)
    blind(**vars(p.parse_args()))
