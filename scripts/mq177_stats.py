"""MQ177 paired question-by-placement contrasts for sealed training decisions.

Called by mq177_score. The contrast can reach four points per question.
Bootstrap and leave-one-group-out denominators always count questions.
"""
from collections import Counter
import numpy as np
from mq77_policy import require, sign
from mq138_score import holm
from mq177_readout import MODELS, METHODS, CELLS

SEED, REPS = 20270102, 10000


def interaction(d):
    require(d.ndim == 2 and d.shape[1] == 4 and np.issubdtype(d.dtype, np.signedinteger)
            and np.isin(d, [-1,0,1]).all(), "cell differences")
    return d[:,0]-d[:,1]-d[:,2]+d[:,3]


def grouped(delta, groups):
    require(len(groups) > 1 and groups.shape == delta.shape and
            np.issubdtype(delta.dtype, np.signedinteger) and (abs(delta) <= 4).all(), "effects")
    _, ix, size = np.unique(groups, return_inverse=True, return_counts=True)
    require(len(size) >= 2, "need multiple clusters")
    w = np.bincount(ix, weights=delta).astype(int)
    active = w[w != 0]
    mass = {0:1}
    for step in active.tolist():
        more = Counter()
        for a, count in mass.items():
            more[a+step] += count
            more[a-step] += count
        mass = more
    require(sum(mass.values()) == 2**len(active), "sign distribution")
    total = int(delta.sum())
    p = sum(n for a,n in mass.items() if abs(a) >= abs(total))/sum(mass.values())
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(w),size=(REPS,len(w)))
    ratios = 100*w[draws].sum(1)/size[draws].sum(1)
    leave = 100*(total-w)/(len(groups)-size)
    return dict(n=len(groups), groups=len(size), active=len(active), total=total, p=p,
                pp=100*total/len(groups), interval_pp=np.percentile(ratios,[2.5,97.5]).tolist(),
                leave_pp=[float(min(leave)),float(max(leave))])


def summary(hits, groups, inference):
    """Input axes are row, cell (QO, WO, QM, WM), then interface."""
    out = {}
    for j,name in enumerate(METHODS):
        a = hits[:,:,j].astype(int)
        effect = a[:,0]-a[:,1]-a[:,2]+a[:,3]
        z = dict(counts=a.sum(0).tolist(), question_at_O=int(sum(a[:,0]-a[:,1])),
                 question_at_M=int(sum(a[:,2]-a[:,3])), interaction=int(effect.sum()))
        if j:
            d = a-hits[:,:,0].astype(int)
            diff = interaction(d)
            z.update(net=d.sum(0).tolist(), fixed=(d>0).sum(0).tolist(),
                     harmed=(d<0).sum(0).tolist(), vs_L=int(diff.sum()))
            if inference:
                z["contrast"] = grouped(diff,groups)
                z["original"] = grouped(d[:,0],groups)
        out[name] = z
    return out


def evaluate(x, y, prior):
    v, m, groups = x["answer"], x["margins"], x["linked"]
    n = len(groups)
    require(n == 198 and len(set(groups)) == 49 and v.shape == m.shape == (n,2,4,4)
            and (sign(m) == v).all() and y.shape == (609,) and np.isin(y,[-1,1]).all(),
            "frozen design")
    target = y[x["ix"]]
    masks = {"primary":np.ones(n,bool)}
    masks.update({k:x["part"] == k for k in ("hand","foot","leg")})
    masks.update(up=x["dy"] < 0, down=x["dy"] > 0)
    models = {}
    for j,model in enumerate(MODELS):
        hit = v[:,j] == target[:,None,None]
        scopes = {}
        for name,mask in masks.items():
            scopes[name] = dict(n=int(sum(mask)), groups=len(set(groups[mask])),
                                methods=summary(hit[mask],groups[mask],name=="primary"))
        hist = prior["answer"][:,j,1:5]
        require(np.array_equal(hist[x["ix"]],v[:,j,0]),"anchor drift")
        refs = {str(len(idx)):(hist[idx] == y[idx,None]).sum(0).tolist()
                for idx in (np.arange(609),prior["ix"])}
        margins = m[:,j]*target[:,None,None]
        detail = {name:dict(mean=margins[:,:,k].mean(0).tolist(),
                            median=np.median(margins[:,:,k],axis=0).tolist(),
                            empty=(v[:,j,:,k] == 0).sum(0).tolist())
                  for k,name in enumerate(METHODS)}
        models[model] = dict(scopes=scopes, anchors=refs, aligned=detail)
    tests = [z["scopes"]["primary"]["methods"]["R"]["contrast"] for z in models.values()]
    for z,p in zip(tests,holm([t["p"] for t in tests]),strict=True):
        z["holm"] = float(p)
    return dict(models=models, cells=CELLS, methods=METHODS, seed=SEED, resamples=REPS,
                primary="R vs L, QO - WO - QM + WM")
