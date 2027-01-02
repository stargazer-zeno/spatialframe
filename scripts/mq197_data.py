"""Reconstruct the MQ197 target vectors from official training joints.

python -B scripts/mq197_data.py KNEES_DATA TORSO_RUN MQ180_PANEL NEW_DIR
Write a sealed array of camera vectors and transforms, without evaluation masks.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_data import source, project, sign, require, same, digest, dump
from mq193_fit import PANEL, panel_data, table, seal, sources

PLAN = Path(__file__).resolve().parents[1]/"reports/mq197_vector/protocol.md"
PIN = "abbde0bea92f28fea74ebc177aafcf9470455f50f00649ec14432b7f00233367"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,PANEL]+sources("81_data","81_views","172_input","172_audit","180_data","193_fit","197_data")


def camera(x,e,ids):
    require(e.ndim==4 and e.shape[1:]==(3,3,4) and x.shape==(len(ids),2,3)
            and np.isfinite(x).all() and np.isfinite(e).all()
            and np.issubdtype(ids.dtype,np.integer) and ((0<=ids)&(ids<len(e))).all(),"dimensions")
    r = e[...,:3]
    orth = abs(r.swapaxes(-1,-2)@r-np.eye(3)).max()
    det = abs(np.linalg.det(r)-1).max()
    require(orth<1e-5 and det<1e-5,"calibration")
    back = np.linalg.inv(r).swapaxes(-2,-1).copy()
    world = x[:,1]-x[:,0]
    y = np.einsum("tvij,tj->tvi",r[ids],world)
    translated = x[:,None]@r[ids].swapaxes(-1,-2)+e[ids,:,:,3][:,:,None,:]
    gap = abs(translated[:,:,1]-translated[:,:,0]-y).max()
    recovered = np.einsum("tvi,tvij->tvj",y,back[ids])
    inverse = abs(recovered-world[:,None]).max()
    require(max(gap,inverse)<=1e-6,"vector identity")
    return y,back,dict(orth=float(orth),det_error=float(det),translation_mm=float(gap),
                       recovery_mm=float(inverse))


def prepare(knees,torso,panel,out):
    version = code()
    d,a,z = source(knees,torso)
    frozen = panel_data(panel)
    ref,aux,_ = project(d,a,z)
    for k in frozen:
        same(ref[k],frozen[k])
    for k,v in table(panel/"aux.npz").items():
        same(aux[k],v)
    ids = frozen["subject"]
    y,back,stats = camera(d["x"][:,:2],d["E"],ids)
    c = frozen["targets"][:,:,0]
    error = float(abs(c+y[:,:,2]).max())
    require(error<=1e-6,"depth offset")
    same(sign(-y[:,:,2]),sign(c))
    stats.update(views=int(c.size),camera_gap_mm=error,cameras=int(len(back)*3))
    out.mkdir()
    np.savez(out/"geometry.npz",subject=ids,y=y,back=back)
    dump(out/"support.json",stats)
    print(stats)
    seal(out,version,PANEL)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("knees","torso","panel","out"):
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
