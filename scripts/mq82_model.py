"""Six-parameter policy and exact worst-case coupled label loss for mq82_fit.

The four schedules of a given source person always share their annotation flip.
A and H orient the two candidates, Y is the resulting body side.
"""
import numpy as np
from mq77_policy import require, sign

A = np.array([-1,-1,1,1])
H = np.array([-1,1,-1,1])
Y = A*H
NAMES = ("R","J","I","T","F")


def features(m,d,p,name):
    """Each row has U,V,W linear forms. Unused parameters stay exactly zero."""
    m,d,p = np.broadcast_arrays(np.tanh(m/2),np.tanh(d/2),p)
    require(name in NAMES and np.isfinite(m+d).all() and np.isin(p,[-1,1]).all(), "features")
    f = np.zeros(m.shape+(3,6),float)
    f[...,0,0] = m
    f[...,0,1] = p*d
    f[...,1,2] = p
    f[...,1,3] = m*d
    if name == "I":
        f[...,0,4] = p
        f[...,1,5] = m
    else:
        f[...,2,4] = d
        f[...,2,5] = p*m
    if name == "F":
        f[...,:2,:] = 0.
    return f


def normalized(z):
    e = np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def joint(weights,f):
    return normalized((f@weights) @ np.stack([A,H,Y]))


def product(q):
    """Path order is --, -+, +-, ++. Keep both one-factor marginals."""
    s = q.reshape(*q.shape[:-1],2,2)
    return (s.sum(-1,keepdims=True)*s.sum(-2,keepdims=True)).reshape(q.shape)


def decode(q,fallback,p,fixed=None):
    """First marginalize to a final answer. Then choose a path within that answer."""
    y = sign(q@Y) if fixed is None else fixed
    y = np.where(y,y,fallback)
    gap = np.where(y==1, q[...,3]-q[...,0], q[...,1]-q[...,2])
    h = sign(gap)
    h = np.where(h,h,p)
    return np.stack([y*h,h],axis=-1)


def objective(f,y,h,name):
    """Smooth base and the rowwise loss increment for simultaneous label reversal."""
    require(f.shape==(len(y),4,3,6) and np.isin(y*h,[-1,1]).all(), "training rows")
    target = np.stack([y*h,h,y],axis=1)
    gt = target[:,None,:,None]*f
    change = 2*gt[:,:,:2].sum(2).mean(1)
    if name in ("R","J"):
        logits = np.einsum("nrsd,sk->nrkd", f, np.stack([A,H,Y]))
        diffs = (logits-gt.sum(2,keepdims=True)).reshape(-1,4,6)
    else:
        fields = {"I":[0,1],"T":[0,1,2],"F":[2]}[name]
        signed = -2*gt[:,:,fields].reshape(-1,6)
        diffs = np.stack([np.zeros_like(signed),signed],axis=1)

    def loss(w):
        z = diffs@w
        peak = z.max(1,keepdims=True)
        e = np.exp(z-peak)
        normalizer = e.sum(1,keepdims=True)
        cost = np.sum(peak+np.log(normalizer))/4 + (w@w)/2
        grad = np.einsum("ij,ijd->d", e/normalizer, diffs)/4 + w
        return cost,grad
    return loss,change


def worst(delta,k):
    """Sum of at most k positive losses. The empty attack always remains feasible."""
    return float(np.maximum(np.sort(delta)[::-1][:k],0).sum())


def optimize(loss,change,k):
    """Use an epigraph of the sum of the k largest positive loss increments.

    Certify suboptimality using any feasible convex combination of flips and a
    global quadratic lower support to the unit-regularized base loss.
    """
    from scipy.optimize import minimize
    n,r = change.shape
    require(0 <= k <= n,"budget")
    w0 = np.zeros(r)
    if not k:
        opt = minimize(loss,w0,jac=True,method="BFGS",options={"gtol":1e-9})
        w = opt.x
        mix = np.zeros(n)
    else:
        def fun(x):
            l,g = loss(x[:r])
            return l+k*x[r]+x[r+1:].sum(), np.r_[g,k,np.ones(n)]
        # s_i >= delta_i - t, s_i and t nonnegative.
        matrix = np.column_stack([-change,np.ones(n),np.eye(n)])
        options = dict(ftol=1e-11,maxiter=500)
        opt = minimize(fun,np.zeros(r+1+n),jac=True,method="SLSQP",
                       bounds=[(None,None)]*r+[(0,None)]*(n+1),
                       constraints=dict(type="ineq",fun=lambda x:matrix@x,jac=lambda x:matrix),
                       options=options)
        w = opt.x[:r]
        delta = change@w
        grad = loss(w)[1]

        def certificate(a):
            g = grad + a@change
            return (g@g)/2 - a@delta, change@g - delta

        check = minimize(certificate,np.zeros(n),method="SLSQP",jac=True,bounds=[(0,1)]*n,
                         constraints=dict(type="ineq",fun=lambda z:k-z.sum(),
                                          jac=lambda z:-np.ones(n)),options=options)
        mix = np.clip(check.x,0.,1.)
        mix *= k/max(k,mix.sum())
    value, gradient = loss(w)
    g = gradient + mix@change
    increase = worst(change@w,k)
    gap = increase-mix@(change@w)+(g@g)/2
    require(np.isfinite(w).all() and -1e-9<=gap<=1e-6,"optimization certificate "+str(gap))
    return w, mix, dict(budget=k,base=float(value),extra=increase,
                        bound=float(max(0,gap)),solver_status=int(opt.status),steps=int(opt.nit))
