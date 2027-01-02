"""MQ203 label-free single-view selection for mq203_lock and its tests.

All IDs refer to the original detector order. Zero is an abstention and is never
a valid selection of the full-frame record. No prediction is passed to select().
"""
import numpy as np
from mq33_routing import MAX_PEOPLE, choose
from mq180_data import require
from mq200_policy import choose as by_score

BASE = ("largest","contrast","central")
ROUTES = BASE+tuple("valid_"+k for k in BASE)


def pool(boxes,scores,keep):
    """Retain the original frame size and remap local, one-based winners."""
    ids = np.flatnonzero(keep)+1
    if not len(ids):
        return [0]*3,["empty"]*3
    group = [tuple(boxes[0])]+[tuple(boxes[j]) for j in ids]
    req = dict(noun=None,cue="plain")
    info = dict(people=len(ids),objects=[])
    biggest = choose("largest","",req,group,info)
    center = choose("central","",req,group,info)
    subset = scores[ids-1]
    if biggest[0] is not None:
        motion = by_score(subset,biggest[0])
    else:
        # The legacy scorer requires a real fallback. Here no largest box exists.
        best = np.flatnonzero(subset==subset.max())
        motion = (int(best[0])+1,"unique") if len(best)==1 else (None,"tie")
    results = (biggest,motion,center)
    return ([0 if j is None else int(ids[j-1]) for j,_ in results],[why for _,why in results])


def select(boxes,logits,valid):
    n = len(boxes)-1
    require(0<n<=MAX_PEOPLE and logits.shape==(n,3) and np.isfinite(logits).all()
            and valid.shape==(n,) and valid.dtype==bool,"inputs")
    score = logits[:,0]-logits[:,1]
    ids,reason = pool(boxes,score,np.ones(n,bool))
    new,why = pool(boxes,score,valid)
    for j,(a,b) in enumerate(zip(ids,new,strict=True)):
        require(not b or valid[b-1],"filtered choice")
        if a and valid[a-1] and a!=b:
            require(j==1 and reason[j]=="tie","changed eligible winner")
    return ids+new,reason+why


def gather(indices,counts,values):
    """Read flat candidate values only at nonzero, in-view selections."""
    require(counts.ndim==1 and (counts>0).all() and counts.sum()==len(values)
            and np.issubdtype(counts.dtype,np.integer) and indices.ndim==2
            and indices.shape[1]==len(counts) and np.issubdtype(indices.dtype,np.integer)
            and (indices>=0).all() and (indices<=counts).all(),"candidate index")
    safe = indices>0
    pos = indices+(np.cumsum(counts)-counts)-1
    chosen = np.zeros((*indices.shape,*values.shape[1:]),dtype=values.dtype)
    chosen[safe] = values[pos[safe]]
    return chosen
