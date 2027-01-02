"""Recount all MQ194 strata and transitions from unrounded scores on CPU.

python -B scripts/mq194_audit.py MQ180 FIT SCORED SCORE_PIN CHECK NEW_JSON
Validates group masks independently and checks all person-weighted effects.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from mq193_fit import table, receipt, digest, require, same, dump
from mq194_check import checked_inputs
from mq194_score import code, ORDER
from mq193_audit import scopes, audit_effect

def decompose(d,raw,pred,m,i,j,k,rec):
    z = d["targets"][m][:,[i,j],0]
    f = raw[m][:,[i,j],k]
    pp = pred[m][:,[i,j],k]
    # Reconstruct per-view components first, then compare each to its target.
    for b,name in ((1,"common_rmse"),(-1,"difference_rmse")):
        v = np.array([.5,b*.5])
        np.testing.assert_allclose(np.linalg.norm(f@v-z@v)/np.sqrt(len(z)),rec[name],rtol=0.,atol=1e-9)
    valid = np.all(pp!=0,axis=1)
    guess = pp[:,0]!=pp[:,1]
    change = np.sign(z[:,0])!=np.sign(z[:,1])
    hit = (pp==np.sign(z)).sum(1)
    agree = valid&(guess==change)
    half = f[:,0]-f[:,1]
    fallback = (change&valid&(abs(half)<abs(f.sum(1)))&
                (np.sign(half)==np.sign(z[:,0])))
    same([(guess&valid).sum(),agree.sum(),(agree&(hit==0)).sum(),fallback.sum()],
         [rec[n] for n in ("predicted_reverse","relation_match","match_both_wrong","suppressed_reverse")])


def audit(old,fit,scored,pin,check,out):
    meta = receipt(scored,pin,code())
    require(json.loads((scored/"inputs.json").read_bytes())["check"]==digest(check),"check source")
    d,a,c,f = checked_inputs(old,fit,meta["parent"])
    r = json.loads((scored/"results.json").read_bytes())
    s = table(scored/"decisions.npz")["pred"]
    raw = f["pred"]
    np.testing.assert_allclose(raw[:,:,0],c["pred"][:,:,1,0],rtol=0,atol=1e-6)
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
            decompose(d,raw,pred,m,i,j,k,rec)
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
        require(set(q["changes"])=={"G-C","G-D","G-T","G-S","G-R","D-C","T-C","S-C","R-C"},"effects")
        for label,effect in q["changes"].items():
            new,previous = label.split("-")
            audit_effect(cells[previous],cells[new],rates[previous],rates[new],effect)
            np.testing.assert_allclose(effect["pooled_pp"],100*((cells[new]==2).mean()-
                                       (cells[previous]==2).mean()),rtol=0.,atol=1e-10)
            count += 1
        fix,loss = cells["G"]==2,cells["C"]==2
        same([[np.sum((ids==h)&fix&~loss),np.sum((ids==h)&~fix&loss)] for h in sub],by[:,8:])
    require(set(r["groups"])==groups,"missing scopes")
    result = dict(parent=pin,groups=len(groups),contrasts=count,signs=raw.size,
                  methods=len(ORDER),components=len(ORDER)*len(groups),people=13,bootstrap=10000,sign_disagreements=0)
    print(result)
    dump(out,result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("old","fit","scored","pin","check","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(p.parse_args()))
