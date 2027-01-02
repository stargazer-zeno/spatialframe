"""Recount all MQ193 strata and transitions from unrounded scores on CPU.

python -B scripts/mq193_audit.py MQ180 FIT SCORED SCORE_PIN CHECK NEW_JSON
Validates group masks independently and checks all person-weighted effects.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from mq193_fit import table, receipt, digest, require, same, dump
from mq193_check import checked_inputs
from mq193_score import code, ORDER

PAIRS = {"LR":(0,2),"LM":(0,1),"MR":(1,2)}


def scopes(d,a):
    c,b = d["targets"].transpose(2,0,1)
    for key,(i,j) in PAIRS.items():
        good = a["valid"][:,i]&a["valid"][:,j]
        strong = good & (np.minimum.reduce([abs(c[:,i]),abs(c[:,j]),abs(b[:,i]),abs(b[:,j])])>=100)
        rev = (c[:,i]>0)!=(c[:,j]>0)
        for suffix,mask in (("reverse",rev),("same",~rev)):
            yield key+"_"+suffix,i,j,mask&strong
            if key=="LR":
                yield "sparse_"+suffix,i,j,mask&strong&(np.remainder(a["frame"],50)==0)
                yield "any_"+suffix,i,j,good&mask
        if key=="LR":
            yield "strong",i,j,strong
            yield "all",i,j,good


def audit_effect(a,b,old,new,r):
    delta = (new-old)*100.
    np.testing.assert_allclose(delta.mean(),r["macro_pp"],atol=1e-10,rtol=0)
    same([(delta>0).sum(),(delta==0).sum(),(delta<0).sum()],r["wins_ties_losses"])
    trans = [[((a==x)&(b==y)).sum() for y in range(3)] for x in range(3)]
    same(trans,r["transitions"])
    same([((a<2)&(b==2)).sum(),((a==2)&(b<2)).sum()],[r["fixed"],r["harmed"]])
    u = r["uncertainty"]
    if len(delta)>1:
        delete = [np.delete(delta,i).mean() for i in range(len(delta))]
        np.testing.assert_allclose([min(delete),max(delete)],u["leave_pp"],atol=1e-10,rtol=0)
        rng = np.random.default_rng(20270102)
        vals = rng.choice(delta,size=(10000,len(delta))).mean(1)
        np.testing.assert_allclose(np.quantile(vals,[.025,.975]),u["interval_pp"],atol=1e-10,rtol=0)
        bits = np.arange(1<<len(delta))[:,None]>>np.arange(len(delta))
        flips = ((bits&1)*2-1)
        p = np.mean(abs((flips*delta).sum(1))>=abs(delta.sum())-1e-10)
        np.testing.assert_allclose(p,u["p"],atol=1e-12,rtol=0)


def audit(old,fit,scored,pin,check,out):
    meta = receipt(scored,pin,code())
    require(json.loads((scored/"inputs.json").read_bytes())["check"]==digest(check),"check source")
    d,a,c,f = checked_inputs(old,fit,meta["parent"])
    r = json.loads((scored/"results.json").read_bytes())
    s = table(scored/"decisions.npz")["pred"]
    raw = np.stack([c["pred"][:,:,1,0],*f["pred"].transpose(2,0,1)],axis=-1)
    pred = np.where(np.abs(raw)>1e-7,np.sign(raw),0).astype(np.int8)
    pred[~d["good"]] = 0
    same(s,pred)
    same(r["order"],list(ORDER))
    groups = set()
    count = 0
    for key,i,j,m in scopes(d,a):
        groups.add(key)
        q = r["groups"][key]
        ids = d["subject"][m]
        sub = np.unique(ids)
        same([m.sum(),len(np.unique(a["clip"][m]))],[q["n"],q["clips"]])
        cells = {}
        rates = {}
        by = np.array(q["subjects"])
        same(sub,by[:,0])
        same([np.count_nonzero(ids==p) for p in sub],by[:,1])
        base = np.sign(d["targets"][:,:,0])
        for k,name in enumerate(ORDER):
            rec = q["methods"][name]
            u = pred[m,i,k]*base[m,i]
            v = pred[m,j,k]*base[m,j]
            ok = (u>0).astype(int)+(v>0).astype(int)
            cells[name] = ok
            same([np.count_nonzero(u>0),np.count_nonzero(v>0)],rec["endpoints"])
            same([np.count_nonzero(ok==t) for t in range(3)],rec["hist"])
            same([((u<0)&(v<0)).sum(),(u*v==0).sum(),(ok==2).sum(),
                  ((u>0)&(v<=0)).sum(),((u<=0)&(v>0)).sum()],
                 [rec[t] for t in ("both_wrong","no_answer","both","only_first","only_second")])
            same([np.count_nonzero(ok[ids==h]==2) for h in sub],by[:,k+2])
            rates[name] = by[:,k+2]/by[:,1]
            np.testing.assert_allclose(100*rates[name].mean(),rec["macro_pct"],rtol=0,atol=1e-10)
        for label,effect in q["changes"].items():
            new,previous = label.split("-")
            audit_effect(cells[previous],cells[new],rates[previous],rates[new],effect)
            count += 1
        fix,loss = cells["J"]==2,cells["I"]==2
        same([[np.sum((ids==h)&fix&~loss),np.sum((ids==h)&~fix&loss)] for h in sub],by[:,6:])
    require(set(r["groups"])==groups,"missing scopes")
    result = dict(parent=pin,groups=len(groups),contrasts=count,signs=raw.size,
                  methods=len(ORDER),people=13,bootstrap=10000,sign_disagreements=0)
    print(result)
    dump(out,result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("old","fit","scored","pin","check","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(p.parse_args()))
