"""Train-source check of a conservative contextual bandit over frozen native answer paths.

Run with a new output directory. Reads all three bound training caches. Uses a
source-held outer fold for each decision; no development or test answers are read.
"""
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
import torch

import run_native_joint_evidence as joint
from eval_native_gain_gate import labels, immutable
from mirrorframe.native_gain_gate import group_folds
from native_chain_scores import SEEDS, check, load, sha
from report_semantic_gain import _bootstrap

PRIOR=np.log([.7,.1,.1,.1])
L2=.003
KL=.02
ROOT=Path("reports/native_joint_evidence_v1")


def features(item,row):
    # All paths already exist at deployment. The visual path is the earlier
    # request-gated prediction, so it cannot access a view the parent did not request.
    actions=[row[k] for k in ("agent","single","direct","visual")]
    z=np.asarray(row["base_logits"])
    probs=np.exp(z-z.max());probs/=probs.sum()
    f=np.asarray(row["features"])
    values=[1.,row["matched"],row["side"] is not None,row["available"],len(z)==4]
    for a in actions:
        values.extend([a==actions[0],probs[a],f[a,0],f[a,1],f[a,18],f[a,20]])
    words=re.findall(r"[a-z]+",item["question"].lower())
    grams=set(words)|{a+" "+b for a,b in zip(words,words[1:])}
    bag=np.zeros(128)
    for token in sorted(grams):
        h=hashlib.blake2s(token.encode(),digest_size=4).digest()
        bag[h[0]%128]+=1 if h[1]%2 else -1
    bag/=max(1,np.linalg.norm(bag))
    return np.r_[np.clip(values,-10,10),bag],actions


def fit(x, rewards, method, reference=PRIOR):
    def loss(flat):
        w=flat.reshape(x.shape[1],4)
        scores=x@w+reference
        lp=scores-np.logaddexp.reduce(scores,axis=1,keepdims=True)
        p=np.exp(lp)
        gain=(p*rewards).sum(1)
        dkl=lp-reference
        kl=(p*dkl).sum(1)
        grad=-p*(rewards-gain[:,None])
        val=-gain
        if method=="CE":
            # Supervision of any expert returning the correct original option.
            active=rewards.any(1)
            denom=np.maximum(gain,1e-12)
            val=np.where(active,-np.log(denom),0.)
            grad=np.where(active[:,None],grad/denom[:,None],0.)
        grad+=KL*p*(dkl-kl[:,None])
        return (val+KL*kl).mean()+L2*.5*np.sum(w*w), (x.T@grad/len(x)+L2*w).ravel()
    flat=torch.zeros(x.shape[1]*4,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([flat],max_iter=400,line_search_fn="strong_wolfe",tolerance_change=1e-12)
    def closure():
        val,grad=loss(flat.detach().numpy())
        flat.grad=torch.from_numpy(grad.copy())
        return torch.tensor(val,dtype=torch.float64)
    opt.step(closure)
    val,grad=loss(flat.detach().numpy())
    check(np.isfinite(val) and np.max(np.abs(grad))<1e-4,"Unconverged optimizer")
    return flat.detach().numpy().reshape(x.shape[1],4)



def main(out):
    out.mkdir(parents=True,exist_ok=False)
    items=joint.public_rows(joint.OLD,"train")
    original=Path(load(ROOT/"resources.json")["run"])
    immutable(out/"protocol.json",dict(source=sha(__file__),train=sha(joint.OLD/"train_public.json"),
              parent=sha(original/"heads_freeze.json"),arms=["agent","single","direct","visual"],
              prior=np.exp(PRIOR).tolist(),kl=KL,l2=L2,fold_seed=20260920,seeds=list(SEEDS)))
    gold=labels("train",{r["id"]:len(r["options"]) for r in items})
    y=np.array(["ABCD".index(gold[r["id"]]["answer"]) for r in items])
    sources=[r["source_group"] for r in items]
    summary={}
    diffs={k:[] for k in ("RL-parent","CE-parent","RL-CE")}
    for seed in SEEDS:
        path=original/str(seed)/"train_features.json"
        check(sha(path)==load(original/str(seed)/"chain_freeze.json")["train_features"],"Frozen row mismatch")
        rows=load(path)
        check([r["id"] for r in rows]==[r["id"] for r in items],"Order mismatch")
        x,arms=map(np.array,zip(*(features(i,r) for i,r in zip(items,rows,strict=True))))
        rewards=(arms==y[:,None]).astype(float)
        d=out/str(seed);d.mkdir()
        pred={"parent":arms[:,0]}
        for method in ("RL","CE"):
            ans=np.full(len(y),-1)
            for j,(train,held) in enumerate(group_folds(sources,20260920)):
                weights=fit(x[train],rewards[train],method)
                selected=(x[held]@weights+PRIOR).argmax(1)
                ans[held]=arms[held,selected]
                immutable(d/f"{method}-{j}.json",dict(weights=weights.tolist(),held=held.tolist()))
            check(np.all(ans>=0),"Unscored row")
            pred[method]=ans
        immutable(d/"predictions.json",[dict(id=i["id"],**{k:int(a[n]) for k,a in pred.items()}) for n,i in enumerate(items)])
        summary[str(seed)]={k:int(sum(a==y)) for k,a in pred.items()}
        for k in diffs:
            a,b=k.split("-")
            delta=(pred[a]==y).astype(int)-(pred[b]==y).astype(int)
            diffs[k].append(delta)
            summary[str(seed)][k]=dict(corrected=int(sum(delta>0)),harmed=int(sum(delta<0)))
    means=_bootstrap(items,{k:np.mean(v,axis=0) for k,v in diffs.items()})
    immutable(out/"metrics.json",dict(seeds=summary,paired=means,train_signal=bool(
        all(d.sum()>0 for d in diffs["RL-parent"]) and means["RL-parent"]["ci95_pp"][0]>0)))
    print(load(out/"metrics.json"),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
