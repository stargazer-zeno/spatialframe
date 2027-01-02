"""Independently reconstruct source moments and all fits on CPU for mq207_score.

Read the lock before any references. Reproduce all raw automatic scores from
NumPy projections and solve in unstandardized rather than centered coordinates.
"""
import numpy as np
from mq180_check import columns
from mq206_check import check
from mq207_fit import inputs,receipt,code as trained,CROSS,table,require,same,sign,prepare


def design(x):
    return np.concatenate((columns(x),np.ones_like(x[...,:1])),axis=-1)


def block(q,k,clip,frame):
    center = (q[:,2:3]+q[:,3:4])/2
    def at(angle,base=None):
        c,s = np.cos(angle),np.sin(angle)
        r = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        p = center+(q-center)@r.T
        uv = p@k.T
        x,ok,_,_ = prepare(uv[:,:,:2]/uv[:,:,2:],(uv[:,:,2]>0)&(p[:,:,2]>0))
        y = p[:,6,2]-p[:,7,2]
        z = design(x)
        if base is not None:
            z[~ok],y[~ok] = base[0][~ok],base[1][~ok]
        else:
            require(ok.all(),"source")
        return z,y
    base = z,y = at(0.)
    p,_ = at(.0001)
    m,_ = at(-.0001)
    j = (p-m)*5000
    dy = q[:,7,0]-q[:,6,0]
    moved = np.empty_like(dy)
    for key in set(clip):
        ids = np.flatnonzero(clip==key)
        ids = ids[np.argsort(frame[ids])]
        moved[ids] = dy[ids[(np.arange(len(ids))+len(ids)//2)%len(ids)]]
    g,h = z.T@z,z.T@y
    ga,ha = g.copy(),h.copy()
    for angle in (np.deg2rad(30),np.deg2rad(-30)):
        x,y1 = at(angle,base)
        ga += x.T@x
        ha += x.T@y1
    return g,h,j.T@j,j.T@dy,j.T@moved,ga/3,ha/3


def solve(parts):
    g,h,d,r,m,ga,ha = (sum(group) for group in zip(*parts,strict=True))
    n = g[-1,-1]
    sd = np.sqrt(np.maximum(0,np.diag(g)/n-(g[-1]/n)**2))
    sd[sd<1e-8] = 1
    sd[-1] = 0
    penalty = .001*n*np.diag(sd**2)
    def fit(a,b):
        return np.linalg.solve(a+penalty,b)
    weight = np.deg2rad(30)**2
    return np.stack([fit(g,h)]+[fit(g+d*weight,h+target*weight)
                               for target in (r,0,m)]+[fit(ga,ha)],1)


def predict(w,x,who):
    z = design(x)
    return np.einsum("...ni,nvic->cv...n",z,w[who])


def verify(knee,torso,cross,path,pin):
    require(receipt(path,pin,trained())["parent"]==CROSS,"lock")
    f = table(path/"fitted.npz")
    d,a = inputs(knee,torso,cross)
    same(a["subject"],f["who"])
    same(a["good"],f["valid"])
    same(a["pred"][:,:,1],f["body"])
    same(f["pred"],np.where(f["valid"],sign(f["raw"]),0))
    blocks = {}
    for h in range(13):
        use = d["subject"]==h
        for c in range(3):
            e = d["E"][h,c]
            q = d["world"][use]@e[:,:3].T+e[:,3]
            blocks[h,c] = block(q,d["K"][h,c],d["clip"][use],d["frame"][use])
    w = np.array([[solve([v for (i,c),v in blocks.items() if i!=h and c!=exclude])
                   for exclude in (2,0)] for h in range(13)])
    # Raw monomials include exactly dependent hip coordinates. Assess the
    # parameters per method and require the original strict score agreement.
    gap = (w-f["params"]).reshape(-1,5)
    relative = np.linalg.norm(gap,axis=0)/np.linalg.norm(w.reshape(-1,5),axis=0)
    require((relative<1e-6).all(),"coefficient norm")
    raw = predict(w,a["x"],a["subject"])
    return f,dict(models=130,relative_l2=relative.tolist(),coef_gap=float(abs(w-f["params"]).max()),
                  automatic_gap_mm=check(raw,f["raw"]),automatic=int(raw.size))
