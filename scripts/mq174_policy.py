"""Pure MQ174 decisions. Called on each frozen, originally separated pair.

Keep screen order in both views. Only convert to anatomical order once.
Full is the fallback for all policies, including an unresolved chosen branch.
"""
import numpy as np
from mq77_policy import require
from mq173_geometry import observe,signed

METHODS=("H","C","I","B","R","S")


def route(category,base):
    """Append predefined and reversed routing, without choosing by availability."""
    require(category in ("step","board") and len(base)==4,"unsupported request")
    h,c,i,b=base
    r,s=(b,c) if category=="step" else (c,b)
    return [h,c,i,b,r,s]


def readout(z,f,xy,joints,category,h,pol):
    require(z.ndim==3 and z.shape[0]==2 and len(f)==2 and xy.shape==(2,2)
            and xy[0,0]<xy[1,0] and joints.shape==(4,3) and abs(h)==abs(pol)==1,
            "invalid input")
    low=signed(xy[1,1]-xy[0,1])
    require(low!=0,"historical height missing")
    obs=[]
    for k in range(2):
        v=observe(z[k] if k==0 else z[k,:,::-1],f[k],xy,joints)
        c=0 if v["camera"] is None else signed(v["camera"])
        b=0 if v["body"] is None else signed(v["body"])
        v["screen"]=route(category,[low,c,c*v["image"],b])
        obs.append(v)
    a,b=(np.array(q["screen"]) for q in obs)
    return obs,np.where(a==b,a,0)*int(h)*int(pol)


def compose(base,index,tools):
    """Retain the original per-model vote outside valid decisions."""
    require(base.ndim==2 and base.shape[1]==3 and tools.shape==(len(index),len(METHODS))
            and len(set(index))==len(index) and np.all((0<=index)&(index<len(base)))
            and np.isin(tools,(-1,0,1)).all() and np.isin(base,(-1,0,1)).all(),"alignment")
    reply=np.repeat(base[:,None,:],len(METHODS),axis=1)
    reply[index]=np.where(tools[:,:,None]!=0,tools[:,:,None],base[index,None,:])
    require(np.array_equal(reply[:,0],base) and (tools[:,0]!=0).all(),"historical mismatch")
    return reply
