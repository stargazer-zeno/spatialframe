"""Same-view depth samples for mq192_measure. All coordinates use the original image."""
import numpy as np
from mq173_geometry import signed
from mq188_data import require, same

METHODS = ("main","half","inside","line","plus","minus")
LINE = METHODS.index("line")
CONTROLS = (0,1,2,4,5)
RADII = (22,11,11,11,11,11)
STEPS = np.arange(1,8,dtype=float)/8
LO,HI = np.triu_indices(7,1)


def along(k,a):
    """Return three oriented lines, keeping the reflection in original coordinates."""
    d = a-k
    n = np.hypot(*d)
    if not np.isfinite(n) or n<=0:
        return None
    t = k+STEPS[:,None]*d
    delta = 45*np.array([-d[1],d[0]])/n
    return t,t+delta,t-delta


def read(grid,xy,r):
    """Read clipped windows. A missing centre invalidates this entire measurement."""
    _,h,w = grid.shape
    if not np.all((xy>=0)&(xy<[w,h])):
        return None,False
    loc = np.minimum(np.rint(xy).astype(int),[w-1,h-1])
    if len(set(map(tuple,loc)))!=len(loc):
        return None,False
    z = np.empty((len(xy),2))
    for i,(x,y) in enumerate(loc):
        u,v = max(0,x-r),min(x+r+1,w)
        t,b = max(0,y-r),min(y+r+1,h)
        z[i,0] = np.median(grid[0,t:b,u:v])
        z[i,1] = np.median(grid[1,t:b,w-v:w-u])
    overlap = bool((np.abs(np.diff(loc,axis=0))<=2*r).all(1).any())
    return z,overlap


def orientation(z):
    """Per-image sign, one result for the image and one for its reflection."""
    require(z.shape in ((2,2),(7,2)),"point layout")
    valid = ((z>1e-4)&(z<1e4)).all(0)
    good = np.where(valid,z,1.).astype(np.float64)
    if len(z)==2:
        direction = good[1]-good[0]
    else:
        inv = 1./good
        slopes = (inv[HI]-inv[LO])/(STEPS[HI]-STEPS[LO])[:,None]
        direction = -np.median(slopes,axis=0)
    return np.array([signed(float(x)) for x in direction])*valid


def stable(signs):
    require(signs.shape[-1]==2 and np.isin(signs,[-1,0,1]).all(),"ternary signs")
    x,y = signs[...,0],signs[...,1]
    return np.where(x==y,x,0)


def verify_line(grid,k,a,index):
    """Independent scalar coordinates, reflected raster and sorted pair slopes."""
    from math import hypot
    from statistics import median
    dx,dy = a-k
    size = hypot(dx,dy)
    if not size:
        return [0,0]
    offset = (0,0,0,0,45,-45)[index]
    r = 22 if index==0 else 11
    ticks = (0,8) if index<2 else (1,7) if index==2 else range(1,8)
    _,height,width = grid.shape
    centers = []
    for i in ticks:
        x = k[0]+dx*i/8-offset*dy/size
        y = k[1]+dy*i/8+offset*dx/size
        if not (0<=x<width and 0<=y<height):
            return [0,0]
        centers.append((min(width-1,round(x)),min(height-1,round(y))))
    if len(centers)!=len(set(centers)):
        return [0,0]
    def single(image):
        d = []
        for x,y in centers:
            vals = image[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
            depth = float(np.median(vals))
            if not 1e-4<depth<1e4:
                return 0
            d.append(depth)
        if len(d)==2:
            delta = d[1]-d[0]
        else:
            delta = median(8*(1/d[i]-1/d[j])/(j-i) for j in range(7) for i in range(j))
        return 1 if delta>1e-12 else -1 if delta< -1e-12 else 0
    return [single(grid[0]),single(grid[1,:,::-1])]


def sample(grid,xy,ok,old):
    """Verify both legacy radii first. Return both signs for every leg and method."""
    require(xy.shape==(4,2) and ok.shape==(4,) and old.shape==(2,2,2),"four joints")
    raw = np.zeros((6,2,2),int)
    z = np.full((6,2,7,2),np.nan)
    overlap = np.zeros((6,2),bool)
    def inspect(i,side,p):
        k,a = xy[[side,side+2]]
        value,touch = read(grid,p,RADII[i])
        overlap[i,side] = touch
        if value is not None:
            z[i,side,:len(value)] = value
            raw[i,side] = orientation(value)
        same(raw[i,side],verify_line(grid,k,a,i))
    for side in (0,1):
        if ok[side] and ok[side+2]:
            for j in (0,1):
                inspect(j,side,xy[[side,side+2]])
    same(raw[:2],old.transpose(0,2,1))
    for side in (0,1):
        if ok[side] and ok[side+2]:
            lines = along(*xy[[side,side+2]])
            if lines is not None:
                inspect(2,side,lines[0][[0,-1]])
                for i,line in enumerate(lines,3):
                    inspect(i,side,line)
    return raw,z,overlap


def variants(s):
    """Original, five two-way support matches, then one common mask for all six."""
    require(s.shape[0]==6 and s.shape[-1]==2 and np.isin(s,[-1,0,1]).all(),"six methods")
    rows = list(s)
    for k in CONTROLS:
        shared = (s[k]!=0)&(s[LINE]!=0)
        rows.extend((s[k]*shared,s[LINE]*shared))
    common = (s!=0).all(0)
    return np.stack(rows+list(s*common))
