"""Audit frozen option heads and train a difficulty-weighted reward update on the supervised answer head.

Invoke with a fresh run directory. Freeze the single reward recipe before dev scoring,
reuse existing features, and grade the historical official set only on positive mean dev gains.
"""
from pathlib import Path
import sys
import numpy as np
import native_option_residual as opt

d,t,w,shared=opt.d,opt.t,opt.w,opt.shared
OLD=Path("artifacts/runs/native_option_20261129T101829Z_pengxingchen-91")


def probability(z):
    return np.exp(z-opt.logsumexp(z,axis=1,keepdims=True))


def audit(start,z,y):
    ix=np.arange(len(y))
    p0,p=probability(start)[ix,y],probability(z)[ix,y]
    prev,now=start.argmax(1),z.argmax(1)
    rows={}
    for k,mask in (("all",np.ones(len(y),bool)),("initial_correct",prev==y),("initial_wrong",prev!=y)):
        delta=p[mask]-p0[mask]
        rows[k]=dict(n=int(mask.sum()),delta_pp=float(delta.mean()*100),up=int(sum(delta>1e-10)),
            down=int(sum(delta < -1e-10)),start=float(p0[mask].mean()),end=float(p[mask].mean()))
    return dict(groups=rows,fixed=int(sum((prev!=y)&(now==y))),harmed=int(sum((prev==y)&(now!=y))))


def train(ref,f,y,method):
    # Outcome reweighting is fixed at the start; gradients never flow through it.
    ix=np.arange(len(y));p0=probability(ref)[ix,y]
    weights=1/np.sqrt(np.maximum(p0,1e-6));weights/=weights.mean()
    start=np.isfinite(ref);one=np.eye(4)[y]
    def loss(v):
        z=ref+f@v
        lp=z-opt.logsumexp(z,axis=1,keepdims=True);p=np.exp(lp)
        if method=="RL":
            val=-weights*p[ix,y]
            grad=(weights*p[ix,y])[:,None]*(p-one)
        else:
            val=-weights*lp[ix,y];grad=weights[:,None]*(p-one)
        diff=np.zeros_like(lp);np.subtract(lp,ref,out=diff,where=start)
        kl=(p*diff).sum(1);grad+=w.cold.KL*p*(diff-kl[:,None])
        return (val+w.cold.KL*kl).mean()+w.cold.L2*(v@v)/2,np.einsum("ij,ijk->k",grad,f)/len(y)+w.cold.L2*v
    v=opt.torch.zeros(f.shape[-1],dtype=opt.torch.float64,requires_grad=True)
    solver=opt.torch.optim.LBFGS([v],max_iter=400,line_search_fn="strong_wolfe",tolerance_change=1e-12)
    def closure():
        value,g=loss(v.detach().numpy())
        v.grad=opt.torch.from_numpy(g.copy())
        return opt.torch.tensor(value,dtype=opt.torch.float64)
    solver.step(closure)
    theta=v.detach().numpy().copy()
    d.check(max(abs(loss(theta)[1]))<1e-4,"Optimizer did not converge")
    return theta


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),previous=d.sha(OLD/"protocol.json"),rule="CE option head as start; fixed inverse square root initial correct probability; same weights for CE and RL; retain KL and L2",official="positive pooled dev RL minus new start and Agent; freeze all predictions first"))
    base=Path(d.load(t.J/"resources.json")["run"]); audits={}; heads={};scores={}
    for split in ("train","dev"):
        items=t.j.public_rows(t.j.OLD,split);y=shared.targets(items,split)
        if split=="dev":
            ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",items,"dev",d.load(base/"study_freeze.json")["assets"]["development_public_sha256"])
        audits[split]={}
        for s in shared.SEEDS:
            if split=="train":
                src=base/str(s)/"train_features.json"
                d.check(d.sha(src)==d.load(src.parent/"chain_freeze.json")["train_features"],"Train source changed")
                rows=d.load(src)
            else:
                rows=d.rows_for(items,t.j.score_rows(t.j.OLD,split,items,s),ev,s)
            ref,f=opt.design(items,rows,s);prev=d.load(OLD/f"heads_{s}.json")
            rl=ref+f@np.array(prev["RL"]);ce=np.array(prev["CE"]);z=ref+f@ce
            audits[split][s]={m:audit(ref,logits,y) for m,logits in (("RL",rl),("CE",z))}
            if split=="train":
                start=z-opt.logsumexp(z,axis=1,keepdims=True)
                heads[s]={m:ce+train(start,f,y,m) for m in ("RL","CE")}
                d.immutable(out/f"heads_{s}.json",{k:v.tolist() for k,v in heads[s].items()})
            else:
                p=d.load(OLD/f"dev_{s}.json")
                d.check(np.array_equal(rl.argmax(1),[v["RL"] for v in p]) and np.array_equal(z.argmax(1),[v["CE"] for v in p]),"Archived prediction mismatch")
                scores[s]={k:int(sum((ref+f@v).argmax(1)==y)) for k,v in heads[s].items()}
                scores[s].update(warm=int(sum(z.argmax(1)==y)),parent=int(sum([v["parent"]==a for v,a in zip(p,y,strict=True)])))
    d.immutable(out/"probability_audit.json",audits);d.immutable(out/"dev.json",scores)
    passed=all(sum(r["RL"]-r[k] for r in scores.values())>0 for k in ("warm","parent"))
    d.immutable(out/"decision.json",dict(test=passed))
    if not passed:return
    items=d.load(shared.TEST/"items.json")
    ev=t.j.joint.evidence_map(shared.TEST/"evidence.json",items,"dev",d.sha(shared.TEST/"evidence.json"))
    for s in shared.SEEDS:
        rows=d.rows_for(items,d.official_scores(shared.TEST,items,s),ev,s)
        h=dict(heads[s],warm=np.array(d.load(OLD/f"heads_{s}.json")["CE"]))
        ref,f=opt.design(items,rows,s)
        ans={k:(ref+f@v).argmax(1) for k,v in h.items()}
        prior=d.load(shared.TEST/f"pred_{s}.json")["rows"]
        d.check(all(r["id"]==q["id"] and r["agent"]==q["parent"] for r,q in zip(rows,prior,strict=True)),"Changed official baseline")
        d.immutable(out/f"pred_{s}.json",dict(rows=[dict(v,**{k:int(a[i]) for k,a in ans.items()}) for i,v in enumerate(prior)]))
    d.immutable(out/"blind.json",{str(s):d.sha(out/f"pred_{s}.json") for s in shared.SEEDS})
    d.grade_saved(out,shared.TEST)


if __name__=="__main__":
    run(Path(sys.argv[1]))
