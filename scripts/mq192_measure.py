"""Sample the original and reflected depth images at the locked shin coordinates.

python -B scripts/mq192_measure.py STREAM CACHE STORE MQ190 MQ191 NEW_DIR
No pair labels, camera targets or correctness flags enter this stage.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from mq180_data import prepare
from mq190_measure import maps, SIZES
from mq191_input import (code as inputs, read_panel, PANEL, PILOT, MEASURE, measured,
                         receipt, array, write, seal, digest, require, sources, same, SENSORS)
from mq192_geometry import sample, stable, METHODS, RADII

PLAN = Path(__file__).resolve().parents[1]/"reports/mq192_shin/protocol.md"
PIN = "6d1e7712938144e2970c95f44b12642be1acf26d54f358c885a7983b54e5a288"
OBS = "6cf07c9f60b15b0ce63902d19537cbad0630dac4f5ec5a74e098a054c4cbad0f"


def code():
    require(digest(PLAN)==PIN,"MQ192 plan")
    return inputs()+[PIN,OBS]+sources("192_geometry","192_measure")


def poses(stream,last,prior):
    receipt(prior/"input",OBS,inputs())
    receipt(last/"measure",MEASURE,measured())
    old = array(prior/"input/sensors.npz")
    pose = array(last/"measure/observations.npz")
    panel = read_panel(stream/"panel",PANEL)
    m = np.isin(panel["clip"],PILOT)
    same(panel["rows"][m],old["rows"])
    same(panel["clip"][m],old["clip"])
    same(np.repeat(PILOT,SIZES),old["clip"].repeat(2))
    same(pose["clip"],old["clip"].repeat(2))
    uv = np.concatenate((panel["uv"][m.repeat(2)][None],pose["uv"]))
    ok = np.concatenate((np.ones((1,136,8),bool),pose["joint_ok"]))
    x,good,_,_ = prepare(uv,ok)
    same(x,old["x"])
    same(good,old["good"])
    return old,uv,ok


def run(stream,cache,store,last,prior,out):
    v = code()
    t = time.monotonic()
    old,uv,ok = poses(stream,last,prior)
    data = []
    clips = []
    for i,j,z in maps(stream.parent,cache,store):
        m = len(data)
        require(i==old["clip"][m//2] and j==clips.count(i),"view order")
        clips.append(i)
        data.append([sample(z,uv[k,m,4:],ok[k,m,4:],old["raw"][k,m,:,:,:2])
                     for k in range(len(SENSORS))])
    same(clips,np.repeat(PILOT,SIZES))
    def collect(col):
        a = np.array([[r[col] for r in views] for views in data])
        return np.moveaxis(a,(0,1,2),(2,1,0))
    raw,depth,touch = [collect(j) for j in (0,1,2)]
    require(raw.shape==(6,5,136,2,2) and depth.shape==(6,5,136,2,7,2)
            and touch.shape==(6,5,136,2),"line layout")
    s = stable(raw)
    same(s[:2],old["stable"][...,:2].transpose(2,0,1,3))
    same(raw[:2],old["raw"][...,:2].transpose(2,0,1,4,3))
    nonzero = (s!=0).sum((2,3))
    support = dict(methods=METHODS,radii=RADII,routes=SENSORS,views=136,clips=PILOT,
                   joint_pairs=(ok[:,:,4:6]&ok[:,:,6:]).sum((1,2)).tolist(),
                   stable=nonzero.tolist(),overlap=touch.sum((2,3)).tolist(),
                   complete=old["good"].sum(1).tolist(),raw_checks=raw.size,
                   valid_pair_checks=int((ok[:,:,4:6]&ok[:,:,6:]).sum()*6*2),
                   depth_maps=272,added_forwards=0,seconds=time.monotonic()-t)
    out.mkdir()
    np.savez(out/"observations.npz",raw=raw,depth=depth,overlap=touch,stable=s,
             x=old["x"],good=old["good"],clip=old["clip"],rows=old["rows"])
    write(out/"support.json",support)
    print("stable",nonzero.tolist(),"elapsed",support["seconds"])
    seal(out,v,parent=OBS)


if __name__=="__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("stream","cache","store","last","prior","out"):
        c.add_argument(k,type=Path)
    run(**vars(c.parse_args()))
