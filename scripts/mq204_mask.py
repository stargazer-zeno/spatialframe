"""Generate equal-area occlusions for mq204_capture. Coordinates refer to the full RGB frame.

Each mask contains indices in the original rectangular crop, before square padding.
The four entries always refer to near, far, random first and random last.
"""
from hashlib import sha256
import numpy as np
from PIL import Image
from mq180_data import require
from mq200_policy import crop

SEGMENTS = ((0,1),(2,3),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7))
MODES = ("near","far","first","last")
SEED = 20270102


def distances(bounds,points):
    l,t,r,b = bounds
    require(r>l and b>t and points.shape==(8,2) and np.isfinite(points).all(),"geometry")
    x = np.arange(l,r,dtype=float)[None,:]+.5
    y = np.arange(t,b,dtype=float)[:,None]+.5
    best = np.full((b-t,r-l),np.inf)
    for i,j in SEGMENTS:
        u,v = points[i]
        dx,dy = points[j]-points[i]
        den = dx*dx+dy*dy
        a = x-u
        c = y-v
        alpha = np.clip((a*dx+c*dy)/den,0.,1.) if den else 0.
        np.minimum(best,(a-alpha*dx)**2+(c-alpha*dy)**2,out=best)
    return best


def masks(bounds,points,view,person):
    require(view>=0 and person>=1,"indices")
    d = distances(bounds,np.asarray(points,float)).ravel()
    n = d.size//5
    require(n>0 and np.isfinite(d).all(),"mask area")
    order = d.argsort(kind="stable")
    rand = np.random.default_rng([SEED,view,person]).permutation(d.size)
    return np.stack((order[:n],order[-n:],rand[:n],rand[-n:]))


def covers(square,bounds,indices):
    """Replace selected pixels in the real area only. Preserve odd-size padding."""
    l,t,r,b = bounds
    w,h = r-l,b-t
    side = max(w,h)
    require(square.mode=="RGB" and square.size==(side,side) and
            indices.shape==(4,w*h//5) and np.issubdtype(indices.dtype,np.integer)
            and (indices>=0).all() and (indices<w*h).all(),"mask")
    out = []
    for mask in indices:
        y,x = np.divmod(mask,w)
        arr = np.array(square)
        arr[(side-h)//2+y,(side-w)//2+x] = 128
        out.append(Image.fromarray(arr))
    return out


def sha(im):
    return sha256(im.tobytes()).hexdigest()


def pose_crop(im,box,meta,j):
    pic,bounds = crop(im,box)
    require(bounds==meta["bounds"][j-1] and sha(pic)==meta["crop_hash"][j-1],"native crop")
    return pic,bounds


def variants(pic,bounds,points,view,j):
    idx = masks(bounds,points,view,j)
    patches = covers(pic,bounds,idx)
    item = dict(person=int(j),bounds=bounds,original=sha(pic),pixels=idx.shape[1],
                masks=[sha256(m.astype("<i8").tobytes()).hexdigest() for m in idx],
                images=[sha(q) for q in patches])
    return patches,item
