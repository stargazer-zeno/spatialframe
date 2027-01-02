"""Geometry for MQ173. Called by the blind readout on frozen predictions.

Coordinates are image-right, down, away. Output votes use screen order until
the final side and question-polarity conversion. Missing measurements give zero.
"""
import numpy as np
from mq77_policy import require

METHODS = ("old","old2d","camera","image","facing","body")


def signed(x,eps=1e-12):
    return int(x>eps)-int(x < -eps)


def sample(z,p):
    h,w=z.shape
    u,v=p
    require(0<=u<w and 0<=v<h,"sample outside")
    x,y=min(w-1,round(u)),min(h-1,round(v))
    r=max(1,round(.01*min(w,h)))
    m=float(np.median(z[max(0,y-r):y+r+1,max(0,x-r):x+r+1]))
    return m if np.isfinite(m) and 1e-4<m<1e4 else None


def lift(p,z,size,f):
    require(f>0 and np.isfinite(f),"focal length")
    return z*np.r_[(np.array(p)-(np.array(size)-1)/2)/f,1.]


def directions(p):
    return (p[0]+p[1]-p[2]-p[3])/2,p[1]-p[0]


def orientation(p):
    u,w=directions(p)
    if min(np.linalg.norm(u),np.linalg.norm(w))<1:
        return 0
    return signed(u[1]*w[0]-u[0]*w[1],1e-9)


def axis(p):
    u,w=directions(p)
    a,b=np.linalg.norm(u),np.linalg.norm(w)
    f=np.cross(u,w)
    norm=np.linalg.norm(f)
    if min(a,b)<=1e-9 or norm<.1*a*b:
        return None
    return f/norm


def observe(z,f,xy,joints):
    """Return one camera margin, one body margin and two facing signals."""
    size = z.shape[::-1]
    a,b=[sample(z,p) for p in xy]
    out=dict(camera=None,body=None,facing=None,image=0,torso=False)
    if a is not None and b is not None:
        out["camera"]=a-b
    if not all(0<=x<size[0] and 0<=y<size[1] and c>=.5
               and np.isfinite([x,y,c]).all() for x,y,c in joints):
        return out
    out["torso"]=True
    pts=joints[:,:2]
    out["image"]=orientation(pts)
    depth=[sample(z,p) for p in pts]
    if None in depth:
        return out
    F=axis(np.array([lift(p,v,size,f) for p,v in zip(pts,depth)]))
    if F is None:
        return out
    s=out["facing"]=float(-F[2])
    if out["camera"] is not None:
        d=lift(xy[1],b,size,f)-lift(xy[0],a,size,f)
        out["body"]=float(d@F)
        # Verify the camera component in this coordinate system.
        require(np.isclose(out["body"],s*(a-b)+d[:2]@F[:2],rtol=1e-10,atol=1e-10),
                "projection convention")
    return out


def rankings(z,f,xy,joints,old):
    require(z.ndim==3 and len(z)==len(f)==len(old)==2 and xy.shape==(2,2)
            and xy[0,0]<xy[1,0] and joints.shape==(4,3),"panel dimensions")
    out=[]
    for k in range(2):
        v=observe(z[k] if k==0 else z[k,:,::-1],f[k],xy,joints)
        c=0 if v["camera"] is None else signed(v["camera"])
        s=0 if v["facing"] is None else signed(v["facing"],1e-9)
        b=0 if v["body"] is None else signed(v["body"])
        prev=signed(old[k])
        v["screen"]=[prev,prev*v["image"],c,c*v["image"],c*s,b]
        out.append(v)
    return out


def decide(screen,h,pol):
    require(screen.shape==(2,len(METHODS)) and np.isin(screen,(-1,0,1)).all()
            and abs(h)==abs(pol)==1,"signed choices")
    return np.where(screen[0]==screen[1],screen[0],0)*int(h)*int(pol)
