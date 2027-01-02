"""Reconstruct MQ195 on CPU and seal anatomical answers before hit replay.

python -B scripts/mq195_check.py MQ181 MQ194_FIT APPLY APPLY_PIN NEW_DIR
Input is pose data and predictions only. No historical hit masks are used.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq150_data import array
from mq180_data import same, require, sign, receipt, dump
from mq180_check import columns
from mq181_data import TAGS, versions
from mq181_apply import sources as old_apply
from mq181_check import METHODS as OLD, restore, code as historical, actions
from mq193_fit import sources, seal
from mq195_apply import code as applied, PHOTO, parameters
from mq195_views import METHODS, NAMES, votes, switches, bounds

APPLY = "6199bc1f29fd6393d4428f9a31c0cdc9604619c73cac6fe4a05c842a85251ae1"
BLIND = "064e8fce38809cfbceaaf893a67fbdabca351be98f7ec6ff01d90936801399f9"


def code():
    return applied()+historical()+[APPLY,BLIND]+sources("180_check","195_check")


def archive(base):
    receipt(base/"panel",PHOTO,versions())
    require(receipt(base/"apply",APPLY,old_apply())["parent"]==PHOTO,"old poses")
    m = receipt(base/"blind",BLIND,historical())
    require(m["panel"]==PHOTO and m["gpu"]==APPLY,"old actions")


def reproduce(x,params):
    phi = columns(x)
    return np.stack([np.einsum("ij,jk->ik",(phi-m)/s,w[:-1],optimize=False)+w[-1]
                     for m,s,w in zip(*params,strict=True)])


def verify(reference,value):
    require(reference.shape==value.shape and np.isfinite(value).all(),"margin shapes")
    np.testing.assert_allclose(reference,value,atol=1e-6,rtol=0.)
    same(sign(reference),sign(value))
    same(sign(reference.mean(0)),sign(value.mean(0)))
    return float(abs(reference-value).max())


def paired(d,old,prior,raw,x,q):
    ix = d["main"]
    keep = d["ok"]
    require(len(ix)==len(set(ix))==(18 if q else 67) and len(d["votes"])==(61 if q else 67)
            and len(set(d["group"][ix]))==(13 if q else 54),"panel")
    same(d["votes"],d["answer"][:,0])
    same(d["ids"],old["ids"])
    same(d["sha"],old["sha"])
    same(actions(d,prior),old["tools"])
    same(restore(d["votes"],ix,old["tools"]),old["answer"])
    hip = d["uv"][:,2:4].mean(1)
    scale = np.linalg.norm(d["uv"][:,:2].mean(1)-hip,axis=1)
    np.testing.assert_allclose((d["uv"][keep]-hip[keep,None])/scale[keep,None,None],
                               x[keep].reshape(-1,8,2),atol=1e-12,rtol=1e-12)
    same(x[~keep],0.)
    c = votes(raw,keep,d["pol"])
    b = sign(prior[:,:,2,1].mean(0))*d["pol"]*keep
    tools = np.column_stack([c,b])
    answer = np.concatenate([restore(d["votes"],ix,tools),d["votes"][:,None]],axis=1)
    for name in ("C","B"):
        same(tools[:,METHODS.index(name)],old["tools"][:,OLD.index(name)])
        same(answer[:,NAMES.index(name)],old["answer"][:,OLD.index(name)])
    return tools,answer


def blind(base,fit,folder,pin,out):
    archive(base)
    require(receipt(folder,pin,applied())["parent"]==PHOTO,"paired sources")
    x = np.load(base/"panel/features.npy",allow_pickle=False)
    orig = array(base/"apply/margins.npz")["batch"]
    pred = array(folder/"margins.npz")
    raw = pred["batch"]
    ref = reproduce(x,parameters(fit))
    require(raw.shape==ref.shape==(13,85,6),"inputs")
    gaps = {k:verify(ref,pred[k]) for k in ("batch","single")}
    gaps["old_C"] = verify(orig[:,:,1,0],raw[:,:,0])
    result = dict(margins=int(raw.size),gaps_mm=gaps,sign_disagreements=0,
                  order=NAMES,panels={})
    out.mkdir()
    for q,(tag,s) in enumerate(zip(TAGS,(slice(0,67),slice(67,85)),strict=True)):
        d,old = [array(base/k/(tag+".npz")) for k in ("panel","blind")]
        tools,answer = paired(d,old,orig[:,s],raw[:,s],x[s],q)
        np.savez(out/(tag+".npz"),answer=answer,tools=tools,ids=d["ids"],sha=d["sha"])
        iv = switches(raw[:,s],d["ok"])
        rec = dict(folds=iv)
        ix = d["main"]
        for name,use in (("eligible",np.ones(len(ix),bool)),("unlinked",d["unlinked"])):
            if name=="unlinked" and not q:
                continue
            if name=="unlinked":
                require(use.dtype==bool and use.sum()==8,"unlinked")
            rec[name] = bounds(tools[use],answer[ix[use]],d["group"][ix[use]])
            print(tag,name,rec[name]["bounds"]["G-C"],"C/B disagreement",rec[name]["disagree"])
        result["panels"][tag] = rec
    dump(out/"recount.json",result)
    print(gaps)
    seal(out,code(),pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("base","fit","folder","pin","out"):
        p.add_argument(key,type=str if key=="pin" else Path)
    blind(**vars(p.parse_args()))
