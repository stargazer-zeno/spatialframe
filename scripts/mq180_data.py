"""Build a sealed single-view design from the public ASPset-510 training archives.

python -B scripts/mq180_data.py MQ81_DATA MQ172 NEW_PANEL
No fitting here. Predictor inputs and evaluation-only auxiliaries are separate.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from mq81_data import require, dump, digest, JOINTS
from mq81_views import load_data, SEAL
from mq172_input import loaded, LABELS, same
from mq172_audit import reference, validate

PLAN = Path(__file__).resolve().parents[1]/"reports/mq180_frames/protocol.md"
PIN = "2390f8133d3c333d6c5fa10f84c0da1eb957ee62a3ad7b871b85923f7b0ab37a"
INPUT = "26036c5e06287aad0916be77911d2ab3509b54330e661c0dfcdca43f7b1b2561"
AXES = "54e01661dc5c4ed6d79ceb1cdc4c62f695739900acfc7b7fa06ca2cb330628f1"
EPS = 1e-7


def sign(x,eps=EPS):
    require(np.isfinite(x).all(),"nonfinite decision")
    return (x>eps).astype(int)-(x<-eps).astype(int)


def prepare(uv,valid):
    """Input pairs are shoulders, hips, knees and ankles. Always left then right."""
    require(uv.shape[-2:]==(8,2) and uv.shape[:-1]==valid.shape,"points")
    hip = (uv[...,2,:]+uv[...,3,:])/2
    up = (uv[...,0,:]+uv[...,1,:])/2-hip
    across = uv[...,1,:]-uv[...,0,:]
    dist = np.linalg.norm(up,axis=-1)
    good = valid.all(-1) & (dist>=1) & np.isfinite(uv).all((-1,-2))
    orient = up[...,1]*across[...,0]-up[...,0]*across[...,1]
    facing = sign(np.where(good & (np.linalg.norm(across,axis=-1)>=1),orient,0.),1e-9)
    norm = (uv-hip[...,None,:])/np.where(good,dist,1.)[...,None,None]
    feat = np.where(good[...,None,None],norm,0.)
    height = sign(np.where(good,uv[...,7,1]-uv[...,6,1],0.),1e-9)
    return feat.reshape(*good.shape,16),good,height,facing


def mispair(clip,valid):
    """Rotate only the variance term. The supervision remains perfectly aligned."""
    order = np.tile(np.arange(len(clip))[:,None],(1,3))
    for key in np.unique(clip):
        i = np.flatnonzero((clip==key)&valid)
        if not len(i):
            continue
        require(len(i)>=3,"too few times")
        for j in (1,2):
            order[i,j] = np.roll(i,-(len(i)*j//3))
    for j in range(3):
        same(np.sort(order[:,j]),np.arange(len(clip)))
        same(clip[order[:,j]],clip)
        same(valid[order[:,j]],valid)
    require((np.diff(np.sort(order[valid],axis=1),axis=1)>0).all(),"same-time control")
    return order


def source(knees,torso):
    d = loaded(torso/"input",INPUT)
    a = load_data(knees)
    for k in ("subject","frame","clip","E","K"):
        same(d[k],a[k])
    for k in ("x","ok"):
        same(d[k][:,:2],a[k][:,:2])
    require(JOINTS==("left_ankle","right_ankle","left_knee","right_knee") and
            LABELS[4:]==("left_hip","right_hip","left_shoulder","right_shoulder"),"joint layout")
    path = torso/"axes"
    require(digest(path/"seal.json")==AXES and
            digest(path/"trace.npz")==json.loads((path/"seal.json").read_bytes())["trace"],"trace")
    with np.load(path/"trace.npz",allow_pickle=False) as f:
        z = dict(f)
    validate(z,reference(d))
    return d,a,z


def project(d,a,z):
    # Compute the body reference again after rotation into each camera frame.
    ids = d["subject"]
    e,k = d["E"][ids],d["K"][ids]
    x = np.concatenate((d["x"],a["x"][:,2:]),axis=1)
    ok = np.concatenate((d["ok"],a["ok"][:,2:]),axis=1)
    require(ok.all() and np.isfinite(x).all(),"unexpected missing sensor data")
    xyz = x[:,None]@e[...,:3].swapaxes(-2,-1)+e[...,3][:,:,None,:]
    delta = xyz[:,:,1]-xyz[:,:,0]
    f = np.cross(xyz[:,:,3]-xyz[:,:,2],xyz[:,:,5]-xyz[:,:,4])
    b = np.sum(f*delta,axis=-1)/np.linalg.norm(f,axis=-1)
    c = -delta[...,2]
    same(sign(b),np.repeat(sign(z["hip_b"])[:,None],3,axis=1))
    np.testing.assert_allclose(c,z["c"],atol=1e-6,rtol=0)
    valid = z["hip_axis"][:,None] & z["ankle"] & (sign(b)!=0) & (sign(c)!=0)
    target = np.stack((z["c"],np.broadcast_to(z["hip_b"][:,None],c.shape)),axis=-1)
    pix = xyz[:,:,[6,7,4,5,8,9,0,1]]@k.swapaxes(-2,-1)
    positive = pix[...,2]>0
    uv = pix[...,:2]/np.where(positive,pix[...,2],1.)[...,None]
    feat,good,height,facing = prepare(uv,positive)
    complete = (valid&good).all(1)
    same(np.unique(ids),np.arange(13))
    same(np.unique(d["clip"]),np.arange(390))
    require(len(ids)==81097 and not np.any(np.diff(d["clip"])<0),"archive layout")
    shift = mispair(d["clip"],complete)
    same(ids[shift],np.broadcast_to(ids[:,None],shift.shape))
    outside = ((uv<0)|(uv>=[3840,2160])).any((-1,-2))
    support = dict(frames=len(ids),views=int(c.size),subjects=13,clips=390,
                   missing_sensors=int((~ok).sum()),outside_views=int(outside.sum()),
                   invalid_input=int((~good).sum()),invalid_target=int((~valid).sum()),
                   complete=int(complete.sum()),world_camera_sign_mismatch=int((sign(b)!=sign(target[...,1])).sum()),
                   max_body_gap_mm=float(abs(b-target[...,1]).max()),
                   max_camera_gap_mm=float(abs(c-z["c"]).max()),
                   shift_times=int(np.count_nonzero(shift!=shift[:,:1])))
    fit = dict(features=feat,good=good,subject=ids,complete=complete,shift=shift,targets=target)
    aux = dict(valid=valid,height=height,facing=facing,oracle=sign(z["shoulder_image"],1e-9),
               frame=d["frame"],clip=d["clip"],outside=outside)
    return fit,aux,support


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,SEAL,INPUT,AXES,digest(Path(__file__))]


def receipt(folder,pin,code):
    require(digest(folder/"seal.json")==pin,"receipt")
    z = json.loads((folder/"seal.json").read_bytes())
    require(z["code"]==code and all(digest(folder/k)==v for k,v in z["files"].items()),"content")
    return z


def create(knees,torso,out):
    ver = versions()
    fit,aux,support = project(*source(knees,torso))
    out.mkdir()
    np.savez(out/"fit.npz",**fit)
    np.savez(out/"aux.npz",**aux)
    dump(out/"support.json",support)
    dump(out/"seal.json",dict(code=ver,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(support)
    print("input seal",digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("knees","torso","out"):
        cli.add_argument(k,type=Path)
    create(**vars(cli.parse_args()))
