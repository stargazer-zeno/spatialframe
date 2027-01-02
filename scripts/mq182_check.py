"""Independent CPU reconstruction of MQ182 world geometry by root products.

python -B scripts/mq182_check.py PANEL PANEL_PIN RUN RUN_PIN MQ172_INPUT NEW_JSON
Verifies root multiplicity, sign boundaries, leg lengths and pixel preservation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq182_data import read, dump, require, receipt, versions, same, sign
from mq182_worlds import code, EPS
from mq172_input import loaded
from mq180_data import INPUT


def project(k,a):
    uv = np.einsum("...ij,...kj->...ki",k,a)
    return uv[...,:2]/uv[...,2:]


def reference(x,k):
    a,knee = x[...,:2,:],x[...,6:8,:]
    # Viète product for ||z ray - knee||^2 = length^2, given one measured root.
    ray = a/a[...,2:]
    length = np.linalg.norm(a-knee,axis=-1)
    alt = ((knee*knee).sum(-1)-length**2)/((ray*ray).sum(-1)*a[...,2])
    multiplicity = abs(alt-a[...,2])>EPS
    good = (alt>0)&multiplicity
    candidate = ray*alt[...,None]
    gap = abs(length-np.linalg.norm(candidate-knee,axis=-1))
    present = alt>0
    pixels = abs(project(k,np.where(present[...,None],candidate,a))-project(k,a))
    summary = dict(bone_mm=float(gap.max()),pixel=float(pixels.max()),
                   rejected=int((~present).sum()),repeat=int((~multiplicity).sum()))
    require(summary["bone_mm"]<1e-6 and summary["pixel"]<1e-7,"preservation")
    u,w = x[...,3,:]-x[...,2,:],x[...,5,:]-x[...,4,:]
    axis = np.cross(u,w)
    norm = np.linalg.norm(axis,axis=-1)
    require((norm>1e-6).all(),"hip axis")
    scores,valid,local = [],[],[]
    for mask in ([False,False],[True,False],[False,True],[True,True]):
        point = np.where(np.array(mask)[:,None],candidate,a)
        c = point[...,0,2]-point[...,1,2]
        b = np.einsum("...i,...i->...",point[...,1,:]-point[...,0,:],axis)/norm
        scores.append(np.stack((c,b),axis=-1))
        valid.append(np.where(mask,good,True).all(-1))
        local.append(point[...,2]-knee[...,2])
    return dict(roots=np.stack([a[...,2],alt],-2),valid=np.stack(valid,-1),
                margins=np.stack(scores,-2),local=np.stack(local,-2)),summary


def calibrated(torso):
    """Transform the world normal by the cofactor matrix of the supplied rotation."""
    d = loaded(torso,INPUT)
    x = d["x"]
    normal = np.cross(x[:,3]-x[:,2],x[:,5]-x[:,4])
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    rot = d["E"][:,[0,2],:,:3]
    factor = np.linalg.inv(rot).swapaxes(-1,-2)*np.linalg.det(rot)[...,None,None]
    direction = np.einsum("nvij,nj->nvi",factor[d["subject"]],normal)
    return direction/np.linalg.norm(direction,axis=-1,keepdims=True),float(abs(
        rot.swapaxes(-1,-2)@rot-np.eye(3)).max())


def verify(panel,pin,run,gpu,torso,out):
    receipt(panel,pin,versions())
    require(receipt(run,gpu,code())["parent"]==pin,"same panel")
    geom = read(panel/"geometry.npz")
    d = read(panel/"context.npz")
    observed = read(run/"trace.npz")
    expected,report = reference(geom["xyz"],geom["K"])
    same(observed["valid"],expected["valid"])
    for key in ("roots","margins","local"):
        a,b = observed[key],expected[key]
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
        same(sign(a),sign(b))
        if key=="margins":
            same(abs(a)>=100,abs(b)>=100)
        report[key+"_gap_mm"] = float(abs(a-b).max())
    same(sign(observed["margins"][:,:,0]),sign(d["target"]))
    actual = observed["margins"][:,:,0]
    world = d["target"]
    np.testing.assert_allclose(actual[...,0],world[...,0],atol=1e-7,rtol=0)
    normal,deviation = calibrated(torso)
    delta = geom["xyz"][:,:,1]-geom["xyz"][:,:,0]
    direct = np.einsum("nvi,nvi->nv",delta,normal)
    np.testing.assert_allclose(actual[...,1],direct,rtol=0,atol=1e-7)
    bound = json.loads((panel/"support.json").read_bytes())["source"]["max_body_gap_mm"]
    gap = abs(actual[...,1]-world[...,1])
    require(gap.max()<=bound+1e-7,"prior three-camera discrepancy")
    same(abs(actual)>=100,abs(world)>=100)
    report.update(rotation_orthogonality_max=deviation,world_body_gap_mm=float(gap.max()),
                  calibrated_gap_mm=float(abs(actual[...,1]-direct).max()),
                  world_sign_changes=0,selection_changes=0)
    report.update(candidates=int(observed["valid"].size),kept=int(observed["valid"].sum()),
                  sign_disagreements=0,work=json.loads((run/"work.json").read_bytes()))
    dump(out,report)
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("run",type=Path)
    p.add_argument("gpu")
    p.add_argument("torso",type=Path)
    p.add_argument("out",type=Path)
    verify(**vars(p.parse_args()))
