"""MQ209 geometry and training input for mq209_train and mq209_score.

Read 3D training joints and calibration only. Reproduce the sealed MQ180
coordinates and directions. Features and ten-joint labels use different scales.
"""
from pathlib import Path
import numpy as np
from mq180_data import (SEAL,INPUT,source,versions,receipt,digest,require,same,prepare,
                        sign,dump)
from mq181_apply import TRAIN
from mq193_fit import sources,seal,table

PLAN = Path(__file__).resolve().parents[1]/"reports/mq209_lifting/protocol.md"
PIN = "de2d6b44fc3752b238d0196d1fbf6155cd2fb627e0744b3c3f419a3340a6a1e8"
EPS = 1e-7
SEED = 20270102


def code():
    require(digest(PLAN)==PIN,"protocol")
    return versions()+[SEAL,INPUT,PIN,TRAIN]+sources("81_views","172_input","180_check",
                       "181_apply","193_fit","209_data")


def axes(q):
    require(q.shape[-2:]==(10,3) and np.isfinite(q).all(),"ten joints")
    d = q[...,1,:]-q[...,0,:]
    f = np.cross(q[...,3,:]-q[...,2,:],q[...,5,:]-q[...,4,:])
    norm = np.linalg.norm(f,axis=-1)
    valid = norm>EPS
    n = f/np.where(valid,norm,1.)[...,None]
    return d,np.where(valid[...,None],n,0.),valid


def values(q):
    d,n,_ = axes(q)
    return np.stack(((d*n).sum(-1),-d[...,2]),axis=-1)


def normalize(q):
    size = np.linalg.norm(q[...,3,:]-q[...,2,:],axis=-1)
    require(np.isfinite(size).all() and (size>EPS).all(),"neck length")
    return (q-q[...,2:3,:])/size[...,None,None],size


def select(ids,held):
    require(ids.ndim==1 and 0<=held<13 and set(ids)==set(range(13)),"subjects")
    rows = np.flatnonzero(ids!=held)
    require(held not in ids[rows] and len(set(ids[rows]))==12,"held")
    return rows


def training(knee,torso,old):
    receipt(old/"panel",TRAIN,versions())
    d,a,_ = source(knee/"data",torso)
    ids = d["subject"]
    world = np.concatenate((d["x"],a["x"][:,2:]),1)
    e,k = d["E"][ids],d["K"][ids]
    q = world[:,None]@e[...,:3].swapaxes(-1,-2)+e[...,3][:,:,None,:]
    require(q.shape==(81097,3,10,3) and d["ok"].all() and a["ok"].all(),"training source")
    p = q[:,:,[6,7,4,5,8,9,0,1]]@k.swapaxes(-1,-2)
    x,good,_,_ = prepare(p[...,:2]/p[...,2:],p[...,2]>0)
    require(good.all(),"input")
    joints,size = normalize(q)
    y = values(joints)
    mm = y*size[...,None]
    with np.load(old/"panel/fit.npz",allow_pickle=False) as f:
        same(f["subject"],ids)
        np.testing.assert_allclose(x,f["features"],rtol=0,atol=1e-11)
        target = f["targets"][...,[1,0]]
    gap = abs(mm-target).max((0,1))
    require(gap[0]<.001 and gap[1]<1e-6,"unit conversion")
    same(sign(mm),sign(target))
    require(axes(joints)[2].all() and (sign(y)!=0).all(),"source directions")
    return dict(x=x,joints=joints,y=y,ids=ids,clip=d["clip"],frame=d["frame"],
                support=dict(times=len(ids),views=int(y.size//2),gap_mm=gap.tolist(),
                             scale_range_mm=[float(size.min()),float(size.max())]))
