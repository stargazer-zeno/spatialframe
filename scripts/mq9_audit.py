"""Sensitivity and offline audit of mq9 heads without changing the primary gate.

Run python scripts/mq9_audit.py RUN RESULTS NEW_JSON using the pose profile.
Reads sealed frozen outputs and fitted heads. No target-domain labels needed.
"""
import argparse
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from mq8_data import digest, dump
from mq9_probe import identity_data, features, grouping, fit, normalize, SESSIONS, SEED


def derange(t,rng):
    groups = defaultdict(list)
    for i in range(0,len(t),2):
        r = t[i]
        groups[r["session"],r["seq"],r["camera"],t[i+1]["camera"],r["left"]].append(i//2)
    result = np.zeros(len(t)//2,dtype=int)
    for rows in groups.values():
        assert len(rows)>1
        for _ in range(1000):
            partners = rng.permutation(rows)
            if (partners!=rows).all():
                result[rows] = partners*2+1
                break
        else:
            raise RuntimeError("Failed to draw a derangement")
    assert sorted(result)==list(range(1,len(t),2))
    return result


def check(root,out,model):
    rows,t,_,scores,_ = identity_data(root/"pilot",root/model)
    x = features(root/model,rows)
    z = scores.mean(1)
    ids = np.array([SESSIONS.index(r["session"]) for r in t[::2]])
    labels = np.array([r["left"] for r in t])
    sham,_ = grouping(t)
    fixed,ft,_,fs,_ = identity_data(root/"fixed",root/(model+"_fixed"))
    fx = features(root/(model+"_fixed"),fixed)
    yf = np.array([r["left"] for r in ft])
    sub = np.array([SESSIONS.index(r["session"]) for r in ft])
    # The spot check of this fixed camera shows an obstruction in front of the hands.
    visible_check = np.array([r["session"]!="p008-cleaning" for r in ft])
    with np.load(out/(model+".npz"),allow_pickle=False) as a:
        assert np.array_equal(a["y"],labels) and np.array_equal(a["sham"],sham)
        result = {}
        for mode in ["single","sync","sham"]:
            for j in range(4):
                mu,w = a[f"{mode}_{j}_mu"],a[f"{mode}_{j}_w"]
                for key,mask,h,b in [("oof",np.repeat(ids//2==j,2),x,z),
                                      ("fixed",sub//2==j,fx,fs.mean(1))]:
                    pred = (b[mask]+normalize(h[mask],mu)@w)>0
                    assert np.array_equal(pred,a[f"{key}_{mode}"][mask]>0)
        for mode in ["camera","xy","frozen","single","sham","sync"]:
            pred = a["oof_"+mode]>0
            hit = (pred==labels).reshape(-1,2)
            both = hit.all(1)
            switch = np.sum(pred[::2]!=pred[1::2])
            assert 2*both.sum()==hit.sum()+switch-len(ids)
            fixed_hit = (a["fixed_"+mode]>0)==yf
            result[mode] = dict(joint=float(np.mean([both[ids==i].mean() for i in range(8)])),
                                fixed_excl=int(fixed_hit[visible_check].sum()))
        decision_shift = int(np.sum((a["oof_sync"]>0)!=(a["oof_sham"]>0)))
        fixed_shift = int(np.sum((a["fixed_sync"]>0)!=(a["fixed_sham"]>0)))
    rng = np.random.default_rng(SEED)
    macro = []
    for k in range(20):
        neg = derange(t,rng)
        s = np.full(len(z),np.nan)
        for j in range(4):
            test = np.repeat(ids//2==j,2)
            mu,w,_ = fit(x,z,labels,"sham",ids//2!=j,neg)
            s[test] = z[test]+normalize(x[test],mu)@w
        assert np.isfinite(s).all()
        joint = ((s>0)==labels).reshape(-1,2).all(1)
        macro.append(float(np.mean([joint[ids==i].mean() for i in range(8)])))
    return dict(metrics=result,replayed=12,changed=decision_shift,fixed_changed=fixed_shift,
                fixed_excl_n=int(visible_check.sum()),random_shams=macro,
                random_ge_sync=sum(v>=result["sync"]["joint"] for v in macro))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("destination",type=Path)
    a = p.parse_args()
    for name,h in json.loads((a.results/"seal.json").read_bytes())["files"].items():
        assert digest(a.results/name)==h
    audit = {k:check(a.run,a.results,k) for k in ["q8","q4"]}
    for k,r in audit.items():
        print(k,r["replayed"],r["changed"],r["fixed_changed"],r["random_ge_sync"])
    dump(a.destination,audit)
