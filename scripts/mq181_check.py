"""CPU reconstruction of MQ181 and blind conversion into anatomical choices.

python -B scripts/mq181_check.py RUN PANEL_PIN APPLY_PIN MQ180 NEW_DIR
Locks both panels, margins, comparator choices and three historical fallbacks.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq77_inputs import load
from mq77_policy import require
from mq150_data import same, array
from mq180_data import receipt, sign
from mq180_check import columns
from mq181_apply import sources, frozen
from mq181_data import TAGS, versions

METHODS = ("Lin","Q","B","Shift","Both","C","BothC","FaceC","Height",
           "AlwaysR","AlwaysL","Double","CenterH","CenterC","CenterI","CenterB",
           "AnkleC","AnkleI","AnkleB")


def code():
    return versions()+sources()+[digest(Path(__file__))]


def reconstruct(x,params):
    features = columns(x)
    estimates = []
    for mean,scale,w,offset in zip(*params,strict=True):
        z = (features-mean)/scale
        estimates.append(np.einsum("ni,ijk->njk",z,w,optimize=False)+offset)
    return np.stack(estimates)


def actions(d,raw):
    require(raw.shape==(13,len(d["main"]),5,2) and np.isfinite(raw).all(),"fold dimensions")
    same(raw[:,:,2,1],raw[:,:,4,1])
    for col in (2,3):
        same(raw[:,:,1,0],raw[:,:,col,0])
    votes = sign(raw.mean(axis=0))
    b = votes[:,2,1]
    c = votes[:,1,0]
    right = np.ones(len(b),int)
    a = np.column_stack((votes[:,:,1],c,votes[:,4,0],c*d["face"],d["height"],
                         right,-right,b*d["h"]))
    a[~d["ok"]] = 0
    tools = np.column_stack((a*d["pol"][:,None],d["geo"]))
    require(tools.shape==(len(b),len(METHODS)) and np.isin(tools,[-1,0,1]).all(),"tools")
    return tools


def restore(votes,ix,tools):
    require(len(set(ix))==len(ix)==len(tools) and ((0<=ix)&(ix<len(votes))).all() and
            votes.shape==(len(votes),3) and np.isin(votes,[-1,0,1]).all(),"row mapping")
    y = np.repeat(votes[:,None,:],tools.shape[1],axis=1)
    y[ix] = np.where(tools[:,:,None]!=0,tools[:,:,None],votes[ix,None,:])
    return y


def blind(root,panel,gpu,old,out):
    receipt(root/"panel",panel,versions())
    meta = receipt(root/"apply",gpu,sources())
    require(meta["parent"]==panel,"mismatched input")
    x = np.load(root/"panel/features.npy",allow_pickle=False)
    estimates = reconstruct(x,frozen(old))
    preds = array(root/"apply/margins.npz")
    logs = {}
    for key in ("batch","single"):
        values = preds[key]
        np.testing.assert_allclose(estimates,values,atol=1e-9,rtol=1e-11)
        same(sign(estimates),sign(values))
        same(sign(estimates.mean(0)),sign(values.mean(0)))
        logs[key] = float(abs(values-estimates).max())
    info = dict(cpu_gap_mm=logs,fold_outputs=int(estimates.size),
                gpu=load(root/"apply/work.json"),methods=list(METHODS),panels={})
    out.mkdir()
    for tag,s in zip(TAGS,(slice(0,67),slice(67,85)),strict=True):
        d = array(root/"panel"/(tag+".npz"))
        uv = d["uv"]
        hip = uv[:,2:4].mean(1)
        trunk = np.linalg.norm(uv[:,:2].mean(1)-hip,axis=1)
        ix = d["ok"]
        norm = (uv[ix]-hip[ix,None])/trunk[ix,None,None]
        np.testing.assert_allclose(norm,x[s][ix].reshape(-1,8,2),rtol=1e-12,atol=1e-12)
        same(x[s][~ix],np.zeros_like(x[s][~ix]))
        scores = preds["batch"][:,s]
        tools = actions(d,scores)
        same(tools,actions(d,estimates[:,s]))
        same(tools,actions(d,preds["single"][:,s]))
        answer = restore(d["votes"],d["main"],tools)
        same(answer[:,2],answer[:,4])
        np.savez(out/(tag+".npz"),tools=tools,answer=answer,ids=d["ids"],sha=d["sha"])
        unanimous = (sign(scores)==sign(scores.mean(0))[None]).all(0)
        info["panels"][tag] = dict(covered=dict(zip(METHODS,(tools!=0).sum(0).tolist(),strict=True)),
              fold_unanimous_body=unanimous[:,:,1].sum(0).tolist(),
              fold_unanimous_camera=unanimous[:,:,0].sum(0).tolist(),
              body_sign_changes=int(sum(tools[:,1]!=tools[:,2])),
              body_margin_change_median_mm=float(np.median(abs(scores.mean(0)[:,2,1]-scores.mean(0)[:,1,1]))))
    dump(out/"recount.json",info)
    dump(out/"seal.json",dict(panel=panel,gpu=gpu,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(logs)
    print("blind",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("panel")
    p.add_argument("gpu")
    p.add_argument("old",type=Path)
    p.add_argument("out",type=Path)
    blind(**vars(p.parse_args()))
