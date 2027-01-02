"""Recount all MQ197 strata and transitions from unrounded scores on CPU.

python -B scripts/mq197_audit.py MQ180 PRIOR_FIT FIT SCORED SCORE_PIN CHECK NEW_JSON
Validates group masks independently and checks all person-weighted effects.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from mq193_fit import table, receipt, digest, require, same, dump
from mq194_audit import decompose
from mq197_score import code, ORDER, read
from mq193_audit import scopes, audit_effect

def audit_vectors(d,c,f,z,raw,r):
    y = d["targets"]
    b = c["pred"][:,:,2,1]
    same((abs(b)>1e-7).all(),True)
    strong = np.min(abs(y),axis=2)>=100
    coherent = y[:,:,0]*y[:,:,1]>0
    scale = lambda a: np.linalg.norm(a.ravel())/np.sqrt(len(a)*3)
    np.testing.assert_allclose(r["true_length_rms"],scale(z["y"]),atol=1e-9,rtol=0)
    for j,k in enumerate(ORDER):
        if k!="G":
            v = f["pred"][:,:,j]
            p = (v[...,None,:]@z["back"][d["subject"]]).squeeze(-2)
            pair = p-p[:,[1,2,0]]
            values = [scale(v),scale(v-z["y"]),scale(pair)/np.sqrt(3),scale(raw[:,:,j]-y[:,:,0])]
            np.testing.assert_allclose(values,[r["methods"][k][q] for q in
                 ("length_rms","vector_rmse","spread_rms","depth_rmse")],rtol=0,atol=1e-8)
        good = (abs(raw[:,:,j])>1e-7)&(raw[:,:,j]*y[:,:,0]>0)
        body = b*y[:,:,1]>0
        for key,cond in (("strong_same",coherent&strong),("strong_opposite",~coherent&strong),
                         ("all",np.ones_like(strong))):
            rec = r["errors"][key][k]
            same([cond.sum(),(good&body&cond).sum(),(good&~body&cond).sum(),
                  (~good&body&cond).sum(),(~good&~body&cond).sum()],
                 [rec[a] for a in ("n","both","body_wrong_only","camera_wrong_only","neither")])
            if j==1:
                baseline = raw[:,:,0]
                now = raw[:,:,1]
                same((abs(raw[:,:,:2])>1e-7).all(),True)
                for low,hi,cell in zip([0,25,100],[25,100,np.inf],r["switches"][key],strict=True):
                    m = cond&(abs(baseline)>=low)&(abs(baseline)<hi)
                    changes = m&(baseline*now<0)
                    same([m.sum(),changes.sum(),(changes&good).sum(),(changes&~good).sum()],
                         [cell[t] for t in ("n","changes","fixed","harmed")])
    same([r["errors"]["strong_opposite"]["C"][t] for t in
          ("n","camera_wrong_only","body_wrong_only","both","neither")],[59639,17027,3294,38124,1194])


def audit(old,shape,fit,scored,pin,check,out):
    meta = receipt(scored,pin,code())
    require(json.loads((scored/"inputs.json").read_bytes())["check"]==digest(check),"check source")
    d,a,c,f,z,raw = read(old,fit,meta["parent"],shape)
    r = json.loads((scored/"results.json").read_bytes())
    s = table(scored/"decisions.npz")["pred"]
    audit_vectors(d,c,f,z,raw,json.loads((scored/"diagnostic.json").read_bytes()))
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
        require(set(q["changes"])=={"V-C","V-D","V-T","V-G","D-C","T-C","G-C"},"effects")
        for label,effect in q["changes"].items():
            new,previous = label.split("-")
            audit_effect(cells[previous],cells[new],rates[previous],rates[new],effect)
            np.testing.assert_allclose(effect["pooled_pp"],100*((cells[new]==2).mean()-
                                       (cells[previous]==2).mean()),rtol=0.,atol=1e-10)
            count += 1
        fix,loss = cells["V"]==2,cells["C"]==2
        same([[np.sum((ids==h)&fix&~loss),np.sum((ids==h)&~fix&loss)] for h in sub],by[:,7:])
    require(set(r["groups"])==groups,"missing scopes")
    result = dict(parent=pin,groups=len(groups),contrasts=count,signs=raw.size,
                  verified_diagnostics=True,methods=len(ORDER),components=len(ORDER)*len(groups),people=13,bootstrap=10000,sign_disagreements=0)
    print(result)
    dump(out,result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("old","shape","fit","scored","pin","check","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(p.parse_args()))
