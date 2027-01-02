"""Smooth convex view losses for mq193_fit. Last coordinate is a free intercept.

X[t,c] already includes the target sign, including on its intercept coordinate.
No visual evidence is mixed across views in the inference feature vector.
"""
import math

from mq180_data import require

REG = .001
TOL = 1e-8
LIMIT = 40
CUTS = 30
ARMIJO = 1e-4
SLACK = 1e-14


def basis(torch,x):
    require(x.ndim==3 and x.shape[1:]==(3,16),"view features")
    a,b = torch.triu_indices(16,16,device=x.device)
    return torch.cat((x,x[...,a]*x[...,b]),dim=-1)


def standardized(torch,train):
    mean = train.mean((0,1))
    scale = train.std((0,1),unbiased=False)
    scale = torch.where(scale<1e-8,1.,scale)
    return mean,scale


def design(torch,x,mean,scale):
    return torch.cat(((x-mean)/scale,torch.ones_like(x[...,:1])),-1)


def pair(torch,x,y,order):
    require(y.shape==order.shape==x.shape[:2] and x.shape[1]==3,"triplets")
    require((y.abs()==1).all().item(),"nonzero targets")
    a = x*y[...,None]
    return a,a[order,torch.arange(3,device=a.device)]


def loss(torch,a,theta,joint,derivatives=True):
    """Return value, gradient and Hessian. Softmax includes a zero-feature null class."""
    n,views,p = a.shape
    require(n>0 and views==3 and theta.shape==(p,),"signed features")
    x = a.reshape(-1,p)
    z = -(x@theta).reshape(n,3)
    if joint:
        logits = torch.cat((z-math.log(3.),torch.zeros_like(z[:,:1])),dim=1)
        f = torch.logsumexp(logits,1).mean()
    else:
        f = torch.logaddexp(torch.zeros_like(z),z).mean()
    f = f+REG*theta[:-1].square().sum()
    if not derivatives:
        return f
    if joint:
        w = torch.softmax(logits,1)[:,:3]
        u = (a*w[...,None]).sum(1)
        g = -u.mean(0)
        h = (x.T@(x*w.reshape(-1,1))-u.T@u)/n
    else:
        q = torch.sigmoid(z).flatten()
        g = -(x.T@q)/(3*n)
        h = (x.T@(x*(q*(1.-q))[:,None]))/(3*n)
    g[:-1] += 2*REG*theta[:-1]
    h.diagonal()[:-1] += 2*REG
    return f,g,(h+h.T)*.5


def solve(torch,a,joint):
    theta = a.new_zeros(a.shape[-1])
    trace = []
    for i in range(LIMIT+1):
        f,g,h = loss(torch,a,theta,joint)
        norm = g.abs().max().item()
        value = f.item()
        require(math.isfinite(value) and math.isfinite(norm),"nonfinite loss or gradient")
        direction = torch.cholesky_solve(g[:,None],torch.linalg.cholesky(h))[:,0]
        slope = (g@direction).item()
        require(math.isfinite(slope) and slope>=0,"invalid Newton decrement")
        row = dict(objective=value,grad_inf=norm,decrement=math.sqrt(slope),step=0.,cuts=0)
        trace.append(row)
        if norm<=TOL:
            return theta,trace
        require(slope>0 and i<LIMIT,"nonconvergence")
        for k in range(CUTS+1):
            step = 2.**(-k)
            candidate = theta-step*direction
            new = loss(torch,a,candidate,joint,False).item()
            require(math.isfinite(new),"nonfinite objective")
            if new<=value-ARMIJO*step*slope+SLACK:
                row.update(step=step,cuts=k)
                theta = candidate
                break
        else:
            raise ValueError("line search failed")
    raise AssertionError("update limit")
