"""Three-dimensional least squares used by mq197_fit.

Rows are camera observations with a free intercept in the last column.
Camera vectors multiply the inverse-transpose calibration on the right.
"""
from mq180_data import require

METHODS = ("C","V","D","T")
TOL = 1e-7
REG = .001


def gram(torch,x,back,counts,diagonal=False):
    """Sum subject-specific 3x3 blocks without expanding per-frame outer products."""
    q = x.shape[-1]
    require(x.ndim==3 and x.shape[1]==3 and sum(counts)==len(x)
            and min(counts)>0 and back.shape==(len(counts),3,3,3),"subject blocks")
    blocks = []
    for b in torch.split(x.reshape(len(x),3*q),counts):
        blocks.append(b.T@b)
    g = torch.stack(blocks).reshape(-1,3,q,3,q)
    h = torch.eye(3,device=x.device,dtype=x.dtype)-1/3
    if diagonal:
        h = torch.diag(h.diagonal())
    cross = torch.einsum("svci,swdi,vw->svcwd",back,back,h)
    return torch.einsum("svawb,svcwd->acbd",g,cross).reshape(3*q,3*q)


def fitted(torch,x,y,back,counts,shift):
    n,q = len(x)*3,x.shape[-1]
    require(x.shape==(len(y),3,q) and y.shape==(len(x),3,3) and len(x)>0 and q>=2 and
            (x[:,:,-1]==1).all().item() and torch.isfinite(y).all().item(),"inputs")
    require(shift.shape==x.shape[:2] and shift.dtype==torch.long and
            (shift.sort(0).values==torch.arange(len(y),device=x.device)[:,None]).all().item(),
            "permutation")
    u = x.reshape(n,q)
    eye = torch.eye(3,dtype=x.dtype,device=x.device)
    system = torch.kron(u.T@u,eye)/n
    system.diagonal()[:-3] += REG
    rhs = (u.T@y.reshape(n,3)).reshape(-1,1)/n
    log,params = {},[]
    for k in METHODS:
        mat = system
        if k!="C":
            part = x[shift,torch.arange(3,device=x.device)] if k=="T" else x
            mat = system+gram(torch,part,back,counts,k=="D")/n
        mat = (mat+mat.T)*.5
        theta = torch.cholesky_solve(rhs,torch.linalg.cholesky(mat))
        residual = 2*(mat@theta-rhs)
        obj = y.square().sum()/n+(theta.T@(mat@theta-2*rhs)).squeeze()
        gap = residual.abs().max().item()
        require(torch.isfinite(obj).item() and gap<=TOL,"normal equations")
        params.append(theta.reshape(q,3))
        log[k] = dict(objective=obj.item(),grad_inf=gap,intercept=theta[-3:,0].tolist())
    return torch.stack(params,1),log
