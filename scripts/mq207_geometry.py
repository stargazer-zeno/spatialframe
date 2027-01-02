"""Source-local geometry for mq207_fit. Input camera points, output raw moments.

Use per-person blocks only. Neither evaluation assignments nor joint three-camera
masks participate. Angles are in radians and coordinates in millimetres.
"""
from math import cos,sin,pi
import numpy as np
from mq180_data import require,same

STEP = 1e-4
DELTA = pi/6


def rotate(t,q,angle):
    h = q[:,2:4].mean(1,keepdim=True)
    x,y,z = (q-h).unbind(-1)
    c,s = cos(angle),sin(angle)
    return h+t.stack((x*c+z*s,y,z*c-x*s),-1)


def design(t,x,intercept=1.):
    i,j = t.triu_indices(16,16,device=x.device)
    return t.cat((x,x[...,i]*x[...,j],t.full_like(x[...,:1],intercept)),-1)


def observe(t,q,k):
    p = q@k.T
    uv = p[:,:,:2]/p[:,:,2:]
    c = uv[:,2:4].mean(1,keepdim=True)
    r = t.linalg.vector_norm(uv[:,:2].mean(1,keepdim=True)-c,dim=2,keepdim=True)
    z = design(t,((uv-c)/r).flatten(1))
    y = q[:,6,2]-q[:,7,2]
    ok = (q[:,:,2]>0).all(1)&(p[:,:,2]>0).all(1)&(r.flatten()>=1)
    return z,y,ok&t.isfinite(z).all(1)&t.isfinite(y)


def analytic(t,q,k):
    """Differentiate the projected 2D hip midpoint, including its motion."""
    x,_,z = (q-q[:,2:4].mean(1,keepdim=True)).unbind(-1)
    p = q@k.T
    v = t.stack((z,t.zeros_like(x),-x),-1)@k.T
    uv = p[:,:,:2]/p[:,:,2:]
    du = (v[:,:,:2]-uv*v[:,:,2:])/p[:,:,2:]
    a = uv-uv[:,2:4].mean(1,keepdim=True)
    da = du-du[:,2:4].mean(1,keepdim=True)
    u = a[:,:2].mean(1,keepdim=True)
    r = t.linalg.vector_norm(u,dim=2,keepdim=True)
    dr = (u*da[:,:2].mean(1,keepdim=True)).sum(2,keepdim=True)/r
    b = (a/r).flatten(1)
    db = ((da-a*dr/r)/r).flatten(1)
    i,j = t.triu_indices(16,16,device=q.device)
    return t.cat((db,b[:,i]*db[:,j]+db[:,i]*b[:,j],t.zeros_like(db[:,:1])),1)


def permutation(clip,frame):
    order = np.empty(len(frame),int)
    for key in np.unique(clip):
        ii = np.flatnonzero(clip==key)
        ii = ii[np.argsort(frame[ii])]
        require(len(ii)>1 and np.all(np.diff(frame[ii])>0),"time order")
        order[ii] = np.roll(ii,-(len(ii)//2))
    same(np.sort(order),np.arange(len(frame)))
    same(clip[order],clip)
    require((frame[order]!=frame).all(),"fixed point")
    return order


def fallback(t,base,new):
    z,y,ok = new
    return t.where(ok[:,None],z,base[0]),t.where(ok,y,base[1]),int((~ok).sum())


def moments(t,q,k,index):
    base = z,y,ok = observe(t,q,k)
    zp,yp,op = observe(t,rotate(t,q,STEP),k)
    zm,ym,om = observe(t,rotate(t,q,-STEP),k)
    require(bool((ok&op&om).all()),"training projection")
    j = (zp-zm)/(2*STEP)
    dy = q[:,7,0]-q[:,6,0]
    expected = analytic(t,q,k)
    # For short projected torsos, curvature inflates the O(h^2) truncation
    # error. Validate the limit with Richardson extrapolation, fit with j.
    hp,_,okp = observe(t,rotate(t,q,STEP/2),k)
    hm,_,okm = observe(t,rotate(t,q,-STEP/2),k)
    require(bool((okp&okm).all()),"half step")
    extrapolated = (4*(hp-hm)/STEP-j)/3
    t.testing.assert_close(extrapolated,expected,rtol=1e-7,atol=1e-7)
    t.testing.assert_close((yp-ym)/(2*STEP),dy,rtol=1e-8,atol=1e-6)
    err = float((j-expected).abs().max())
    g,h = z.T@z,z.T@y
    ga,ha,bad = g.clone(),h.clone(),0
    for angle in (-DELTA,DELTA):
        aug = observe(t,rotate(t,q,angle),k)
        keep = aug[2]
        t.testing.assert_close(aug[1][keep],(y*cos(angle)+dy*sin(angle))[keep])
        za,ya,n = fallback(t,base,aug)
        ga += za.T@za
        ha += za.T@ya
        bad += n
    return (g,h,j.T@j,j.T@dy,j.T@dy[index],ga/3,ha/3),err,bad
