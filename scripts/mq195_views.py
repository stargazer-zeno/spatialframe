"""Transfer MQ194 regressions to MQ181 poses with anatomical voting.

Used by mq195_apply and mq195_check. Keep training folds separate until the
continuous predictions are averaged. Never remap anatomical labels by screen x.
"""
import numpy as np
from mq180_data import sign, require, same
from mq194_fit import METHODS as MODELS

METHODS = MODELS+("B",)
NAMES = METHODS+("Full",)
PAIRS = tuple(("G",k) for k in NAMES if k!="G")+tuple((k,"C") for k in NAMES[2:7])+(
    ("C","Full"),("B","Full"))


def project(torch,x,mean,scale,theta):
    require(x.ndim==2 and x.shape[1]==16 and mean.shape==scale.shape==(13,152)
            and theta.shape==(13,153,len(MODELS)),"projection layout")
    i,j = torch.triu_indices(16,16,device=x.device)
    f = torch.cat([x,x[:,i]*x[:,j]],dim=1)
    norm = (f[None,:,:]-mean[:,None,:])/scale[:,None,:]
    return torch.bmm(norm,theta[:,:-1,:])+theta[:,None,-1,:]


def votes(raw,valid,polarity):
    n = len(valid)
    require(raw.shape==(13,n,len(MODELS)) and np.isfinite(raw).all() and
            valid.dtype==bool and valid.shape==(n,) and polarity.shape==(n,) and
            (abs(polarity)==1).all(),"transfer input")
    return sign(raw.mean(axis=0))*polarity[:,None]*valid[:,None]


def switches(raw,valid):
    """Categorize fold-sign changes before restoring direction and fallback."""
    require(raw.shape==(13,len(valid),len(MODELS)) and valid.dtype==bool,"fold shape")
    fold = sign(raw)
    pooled = sign(raw.mean(0))
    before = np.any(fold[:,:,0]!=fold[:,:,1],axis=0)
    after = pooled[:,0]!=pooled[:,1]
    counts = [[int((valid&(before==i)&(after==j)).sum()) for j in range(2)] for i in range(2)]
    same(np.sum(counts),valid.sum())
    diff = raw[:,:,1]-raw[:,:,0]
    shift = abs(diff.mean(0))[valid]
    return dict(fold_vs_mean=counts,invalid=int((~valid).sum()),
                fold_sign_changes=int(np.count_nonzero(fold[:,valid,0]!=fold[:,valid,1])),
                unanimous=(fold[:,valid]==pooled[None,valid]).all(0).sum(0).tolist(),
                median_mm=float(np.median(shift)) if len(shift) else None,
                max_mm=float(np.max(shift)) if len(shift) else None)


def bounds(tools,answers,groups):
    n = len(groups)
    require(n>0 and answers.shape==(n,len(NAMES),3) and tools.shape==(n,len(METHODS)),
            "aligned scope")
    bounds = {}
    for name,base in PAIRS:
        i,j = NAMES.index(name),NAMES.index(base)
        diff = answers[:,i]!=answers[:,j]
        bounds[name+"-"+base] = dict(changed=diff.sum(0).tolist(),
                   max_pp=(100*diff.mean(0)).tolist(),
                   groups=[len(set(groups[m])) for m in diff.T])
    c,g,b = (tools[:,METHODS.index(k)] for k in ("C","G","B"))
    common = (c!=0)&(b!=0)
    disagree = common&(c!=b)
    agree = common&(c==b)
    return dict(n=n,groups=len(set(groups)),actions=(tools!=0).sum(0).tolist(),bounds=bounds,
                common=int(common.sum()),disagree=int(disagree.sum()),
                disagree_groups=len(set(groups[disagree])),agree=int(agree.sum()),
                toward_body=int((disagree&(g==b)).sum()),
                away_from_body=int((agree&(g!=b)&(g!=0)).sum()),
                missing_g=int((common&(g==0)).sum()))
