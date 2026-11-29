"""Fit a linear option residual on the frozen warm policy and compare exact reward with CE.

Usage: python scripts/native_option_residual.py OUT. Uses train labels for fitting;
all dev heads and predictions are saved before dev scoring. The official endpoint
opens only for a positive mean dev RL gain over both the exact start and the Agent.
"""
from pathlib import Path
import sys
import numpy as np
import torch


def logsumexp(x,axis=None,keepdims=False):
    return np.logaddexp.reduce(x,axis=axis,keepdims=keepdims)
import native_shared_residual as shared

d,t,w=shared.d,shared.t,shared.w


def design(items,rows,seed):
    x,arms=w.design(items,rows)
    h=np.array(d.load(shared.HIST/f"heads_{seed}.json")["warm"])
    z=x@h+w.cold.PRIOR
    path=np.exp(z-logsumexp(z,axis=1,keepdims=True))
    # The strongest supporting path reproduces the deployed warm argmax.
    n=len(items)
    logits=np.full((n,4),-np.inf)
    features=np.zeros((n,4,22))
    for i,row in enumerate(rows):
        k=len(items[i]["options"])
        visual=np.asarray(row["base_logits"])
        backup=np.exp(visual-logsumexp(visual))*path[i].min()
        mass=[max(path[i][arms[i]==a],default=backup[a]*0.5) for a in range(k)]
        logits[i,:k]=np.log(mass)
        features[i,:k]=np.clip(row["features"],-10,10)
    ref=logits-logsumexp(logits,axis=1,keepdims=True)
    d.check(np.array_equal(ref.argmax(1),w.answers(x,arms,h)),"Warm prediction mismatch")
    return ref,features


def fit(ref,f,y,method):
    valid=np.isfinite(ref)
    target=np.eye(4)[y]
    def loss(theta):
        z=ref+f@theta
        lp=z-logsumexp(z,axis=1,keepdims=True)
        p=np.exp(lp)
        lr=np.zeros_like(p)
        np.subtract(lp,ref,out=lr,where=valid)
        kl=(p*lr).sum(1)
        gain=(p*target).sum(1)
        if method=="RL":
            value=-gain; grad=-p*(target-gain[:,None])
        else:
            value=-lp[np.arange(len(y)),y];grad=p-target
        grad+=w.cold.KL*p*(lr-kl[:,None])
        return ((value+w.cold.KL*kl).mean()+w.cold.L2*(theta@theta)/2,
                np.einsum("ij,ijk->k",grad,f)/len(y)+w.cold.L2*theta)
    theta=torch.zeros(f.shape[-1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([theta],max_iter=400,line_search_fn="strong_wolfe",tolerance_change=1e-12)
    def closure():
        value,g=loss(theta.detach().numpy())
        theta.grad=torch.from_numpy(g.copy())
        return torch.tensor(value,dtype=torch.float64)
    opt.step(closure)
    v=theta.detach().numpy().copy()
    d.check(np.max(np.abs(loss(v)[1]))<1e-4,"Unconverged option residual")
    return v


def predictions(items,rows,s,h):
    ref,f=design(items,rows,s)
    answers={m:(ref+f@v).argmax(1) for m,v in h.items()}
    return [dict(id=i["id"],source_group=i["source_group"],parent=r["agent"],single=r["single"],warm=int(ref[j].argmax()),
                 **{k:int(v[j]) for k,v in answers.items()}) for j,(i,r) in enumerate(zip(items,rows,strict=True))]


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),design="warm max supporting probability; unsupported option gets half minimum path probability times normalized parent probability; linear 22-feature option residual",kl=w.cold.KL,l2=w.cold.L2,gate="dev positive average RL-warm and RL-parent; retain matched CE"))
    base=Path(d.load(t.J/"resources.json")["run"])
    items=t.j.public_rows(t.j.OLD,"train")
    y=shared.targets(items,"train")
    heads={}
    for s in shared.SEEDS:
        path=base/str(s)/"train_features.json"
        d.check(d.sha(path)==d.load(path.parent/"chain_freeze.json")["train_features"],"Train features")
        ref,f=design(items,d.load(path),s)
        heads[s]={m:fit(ref,f,y,m) for m in ("RL","CE")}
        d.immutable(out/f"heads_{s}.json",{m:v.tolist() for m,v in heads[s].items()})
    dev=t.j.public_rows(t.j.OLD,"dev")
    ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",dev,"dev",d.load(base/"study_freeze.json")["assets"]["development_public_sha256"])
    for s in shared.SEEDS:
        rows=d.rows_for(dev,t.j.score_rows(t.j.OLD,"dev",dev,s),ev,s)
        preds=predictions(dev,rows,s,heads[s])
        d.check([r["warm"] for r in preds]==d.load(shared.HIST/f"dev_{s}.json")["warm"],"Dev replay")
        d.immutable(out/f"dev_{s}.json",preds)
    y=shared.targets(dev,"dev")
    pp={s:{m:np.array([r[m] for r in d.load(out/f"dev_{s}.json")]) for m in ("parent","warm","RL","CE")} for s in shared.SEEDS}
    ds=shared.stats(pp,y);d.immutable(out/"dev_metrics.json",ds)
    passed=all(sum(r["RL"]-r[m] for r in ds.values())>0 for m in ("warm","parent"))
    d.immutable(out/"decision.json",dict(test=passed))
    if not passed:return
    items=d.load(shared.TEST/"items.json")
    ev=t.j.joint.evidence_map(shared.TEST/"evidence.json",items,"dev",d.sha(shared.TEST/"evidence.json"))
    for s in shared.SEEDS:
        rows=d.rows_for(items,d.official_scores(shared.TEST,items,s),ev,s)
        preds=predictions(items,rows,s,heads[s])
        old=d.load(shared.TEST/f"pred_{s}.json")["rows"]
        d.check(all(all(a[k]==b[k] for k in ("id","single","parent","warm")) for a,b in zip(old,preds,strict=True)),"Test replay")
        d.immutable(out/f"pred_{s}.json",dict(rows=preds))
    d.immutable(out/"blind.json",{str(s):d.sha(out/f"pred_{s}.json") for s in shared.SEEDS})
    d.grade_saved(out,shared.TEST)


if __name__=="__main__":
    run(Path(sys.argv[1]))
