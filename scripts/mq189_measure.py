"""Measure the same cached maps at fixed and automatic coordinates, no target signs.

python -B scripts/mq189_measure.py PRIOR CACHE STORE CAPTURE CAPTURE_PIN OUT
Reject changed RGB, frozen pose, depth, and reference sources before use.
"""
import argparse
from pathlib import Path

import numpy as np
from mq180_data import prepare
from mq183_check import reference
from mq187_capture import measure
from mq188_data import indices, array, sources, require, same, write, digest, read_panel
from mq188_capture import compare, code as depth_code, validate, ORDERS
from mq188_lock import phase_receipt
from mq189_capture import (CLIPS, SIZE, ROUTES, PANEL, code as pose_code, recover, seal)

MAPS = "ee25e515931a92e1f932614c5b9dea31f7a59384e0d1503ad0674fe550bab66d"
JOINTS = [5,6,11,12,13,14,15,16]
SENSORS = ("projection",)+ROUTES


def code():
    return pose_code()+depth_code()+[MAPS]+sources("188_lock","189_measure")


def points(joints):
    body = np.asarray(joints,float)[JOINTS]
    xy = body[:,:2]
    ok = np.isfinite(body).all(-1) & (body[:,2]>=.5)
    ok &= ((xy>=0)&(xy<SIZE)).all(-1)
    return xy,ok


def selected(rows,route):
    uv,valid = np.zeros((len(rows),8,2)),np.zeros((len(rows),8),bool)
    for i,r in enumerate(rows):
        j = r["choices"][route][0]
        if j is not None:
            uv[i],valid[i] = points(r["joints"][j])
    return uv,valid


def channels(ok):
    return ok[..., [2,3,2,0]] & ok[..., [0,1,3,1]]


def sample(torch,grid,xy,ok):
    # Inactive slots take an in-range dummy index and never supply a sign.
    safe = np.where(ok[:,None],xy,0.)
    values,bounds = reference(grid,safe)
    a = {k:v[:2].copy() for k,v in values.items()}
    compare(a,measure(torch,grid,safe,"cpu"))
    a["depth"][...,~ok] = 0
    for k in ("valid","gap","relative","signs","stable"):
        a[k][...,~channels(ok)] = 0
    bounds[:,~ok] = 0
    return dict(**a,bounds=bounds[:2])


def build(prior,cache,store,capture,pin,out):
    import torch
    torch.set_num_threads(1)
    version = code()
    rows,_ = recover(cache,capture,pin)
    meta = phase_receipt(store,"pilot",MAPS,ORDERS["pilot"],depth_code())
    require(meta["panel"]==PANEL,"depth panel")
    panel = read_panel(prior/"panel",PANEL)
    m = np.isin(panel["clip"],CLIPS)
    same(panel["subject"][m],1)
    same(panel["frame"][m],np.tile(np.arange(0,200,50),2))
    uv,valid = map(np.stack,zip((panel["uv"][m.repeat(2)],np.ones((16,8),bool)),
                                *(selected(rows,r) for r in ROUTES)))
    x,good,_,_ = prepare(uv,valid)
    np.testing.assert_allclose(x[0],panel["x"][m.repeat(2)],atol=1e-11,rtol=0)
    traces = []
    for i in CLIPS:
        _,view = indices(panel,i)
        n = int(view.sum())
        require(n==8,"clip coverage")
        d,_ = validate(store,cache,PANEL,i,n,True)
        previous = array(d/"trace.npz")
        for j in range(n):
            idx = len(traces)
            same(uv[0,idx],panel["uv"][view][j])
            grids = array(d/f"pair{j}.npz")
            z = grids["depth"]
            require(z.shape==(2,2160,3840) and z.dtype==np.float32 and
                    np.isfinite(grids["f"]).all() and (grids["f"]>0).all(),"original maps")
            records = [sample(torch,z,u[idx,4:],v[idx,4:]) for u,v in zip(uv,valid)]
            compare({k:records[0][k] for k in previous},{k:v[j] for k,v in previous.items()})
            traces.append(records)
    arrays = {k:np.stack([[t[j][k] for t in traces] for j in range(len(SENSORS))])
              for k in traces[0][0]}
    out.mkdir()
    np.savez(out/"observations.npz",uv=uv,joint_ok=valid,x=x,good=good,rows=panel["rows"][m],**arrays)
    summary = dict(sensors=SENSORS,images=len(rows),maps=2*len(rows),forward_calls=0,
                   feature_valid=good.sum(1).tolist(),joints=valid.sum(1).tolist(),
                   depth_positions=int(valid[:,:,4:].sum()*4),reference_replayed=len(rows),
                   windows=[22,11],torch=torch.__version__,numpy=np.__version__)
    write(out/"support.json",summary)
    print(summary)
    seal(out,version,capture=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior","cache","store","capture","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    build(**vars(p.parse_args()))
