"""Weighted three-camera squared errors for mq194_fit and synthetic tests.

Input is standardized per-view design with an appended one, and signed distances
in millimetres. Return each independent model and its training diagnostics.
"""
from mq180_data import require

METHODS = ("C","G","D","T","S","R")
REG = .001
TOL = 1e-7


def matrix(torch,y,key):
    require(key in METHODS and y.ndim==2 and y.shape[1]==3 and
            torch.isfinite(y).all().item(),"projection")
    eye = torch.eye(3,dtype=y.dtype,device=y.device).expand(len(y),3,3)
    if key=="C":
        return eye
    z = y.sign() if key=="S" else y
    norm2 = z.square().sum(1)[:,None,None]
    p = (z[:,:,None]*z[:,None,:])/norm2.masked_fill(norm2==0,1.)
    a = .75*(eye+p) if key=="R" else .6*(2*eye-p)
    if key=="D":
        a = torch.diag_embed(a.diagonal(dim1=-2,dim2=-1))
    return torch.where(norm2>0,a,eye)


def arrange(torch,x,y,mis):
    require(x.shape[:2]==y.shape==mis.shape and y.shape[1]==3 and
            mis.dtype==torch.long,"shape")
    n = len(y)
    require((torch.sort(mis,0).values==torch.arange(n,device=x.device)[:,None]).all().item(),
            "permutation")
    cols = torch.arange(3,device=x.device)
    return x[mis,cols],y[mis,cols]


def solve(torch,x,y,key):
    """Jointly solve the free intercept. Nonconstant precision affects centering."""
    require(x.ndim==3 and y.shape==x.shape[:2] and len(x)>0 and
            (x[:,:,-1]==1).all().item(),"design")
    a = matrix(torch,y,key)
    u = x.flatten(0,1)
    n = len(u)
    gram = (u.T@(a@x).flatten(0,1))/n
    gram.diagonal()[:-1] += REG
    rhs = (u.T@(a@y.unsqueeze(-1)).reshape(n,1))/n
    chol = torch.linalg.cholesky((gram+gram.T)*.5)
    w = torch.cholesky_solve(rhs,chol).flatten()
    e = (u@w).reshape_as(y)-y
    ae = (a@e[...,None]).squeeze(-1)
    obj = (e*ae).mean()+REG*w[:-1].square().sum()
    grad = 2*(u.T@ae.flatten())/n
    grad[:-1] += 2*REG*w[:-1]
    err = grad.abs().max().item()
    require(torch.isfinite(obj).item() and err<=TOL,"normal equation residual")
    return w,dict(objective=obj.item(),grad_inf=err,intercept=w[-1].item())
