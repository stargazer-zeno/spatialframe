"""Collect native, mirrored and tighter RTMW observations for MQ201.

python -B scripts/mq201_capture.py CACHE MQ198 MODELS NEW_DIR
Recheck the old detector and RGB receipts. No annotations or direction targets.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import os
import sys
import numpy as np
from PIL import Image
from mq8_data import POSE, POSE_SHA
from mq33_backends import pose_batch, versions
from mq180_data import dump, require, digest, receipt
from mq188_media import locate, index, rgb
from mq189_capture import PANEL, SIZE, seal
from mq193_fit import sources, table
from mq198_capture import records, recover, code as captured

PLAN = Path(__file__).resolve().parents[1]/"reports/mq201_knees/protocol.md"
PIN = "51dcc9eca225a828004197b1d43013163fa115ed2c6d18621c947ee080dffcac"
PAST = "a7cd86ef1a426190218a86eb4fc094949dbe2801da7cc4fe29379043df92ab79"
MODES = ("native","flip","tight")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return captured()+[PAST,PIN,POSE_SHA]+sources("8_data","33_backends","201_capture")


def boxes(box,width):
    a,b,c,d = box
    require(a<c and b<d and np.isfinite(box).all(),"box")
    u,v = .1*(c-a),.1*(d-b)
    return [box,[width-c,b,width-a,d],[a+u,b+v,c-u,d-v]]


def engine(models):
    from rtmlib import RTMPose
    import cv2
    import onnxruntime as ort
    require(digest(models/POSE)==POSE_SHA,"RTMW")
    cv2.setNumThreads(1)
    original = ort.InferenceSession

    def limited(*args,**kwargs):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        return original(*args,**kwargs,sess_options=opt)

    with patch.object(ort,"InferenceSession",limited):
        return RTMPose(str(models/POSE),model_input_size=(192,256),to_openpose=False,
                       backend="onnxruntime",device="cpu")


def observe(tool,im,box):
    """Retain both unnormalised axes in the input view, before any side exchange."""
    info = {}
    post = tool.postprocess

    def record(outputs,center,scale):
        x,y = outputs
        require(not info and x.shape==(1,133,384) and y.shape==(1,133,512),"one pose")
        info.update(rx=x[0,13:15].copy(),ry=y[0,13:15].copy(),center=center,scale=scale)
        return post(outputs,center,scale)

    with patch.object(tool,"postprocess",record):
        pt = pose_batch(tool,im,[box])[0]
    return dict(**info,pts=pt,box=box)


def check(d):
    for k,shape in dict(pts=(133,3),rx=(2,384),ry=(2,512),center=(2,),scale=(2,),box=(4,)).items():
        a = d[k]
        require(a.shape==(130,3,*shape) and np.isfinite(a).all(),k)
    a,b,c,e = d["box"].transpose(2,0,1)
    np.testing.assert_allclose(d["center"],np.stack([a+c,b+e],-1)/2,rtol=1e-6,atol=.001)
    w = np.maximum(c-a,.75*(e-b))*1.25
    np.testing.assert_allclose(d["scale"],np.stack([w,w/.75],-1),rtol=1e-6,atol=.001)
    require((w>0).all(),"crop size")


def read(path,pin):
    require(receipt(path,pin,code())["parent"]==PAST,"capture")
    d = table(path/"poses.npz")
    check(d)
    return d


def capture(cache,past,models,out):
    ver = code()
    rows = recover(past/"panel",past/"capture",PAST)
    roster = records(past/"panel")
    out.mkdir()
    dump(out/"config.json",dict(weight=POSE_SHA,packages=versions(),pid=os.getpid(),
         python=sys.version,threads=[2,1],device="cpu",modes=MODES))
    start = monotonic()
    tool = engine(models)
    init = monotonic()-start
    obs,seconds,worst = [],np.zeros(3),0.
    for t,q in enumerate(roster):
        clip = q["clip"]
        require(digest(index(cache,clip))==q["receipt"],"clip receipt")
        folder,r = locate(cache,clip,PANEL,q["views"])
        for view,h in enumerate(q["hashes"]):
            i = 2*t+view
            row = rows[i]
            j = q["first"]+view
            require(row["sha"]==h==r["files"][f"{j}.rgb"][1],"pixel order")
            im = Image.fromarray(rgb(folder,r,j))
            require(tuple(im.size)==tuple(SIZE),"geometry")
            k = row["choices"]["largest"][0]
            orig = row["joints"][k]
            for m,box in enumerate(boxes(row["boxes"][k],im.width)):
                tick = monotonic()
                pic = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if m==1 else im
                result = observe(tool,pic,box)
                seconds[m] += monotonic()-tick
                if m==0:
                    gap = float(abs(np.asarray(result["pts"])-orig).max())
                    require(gap<=1e-5,"native mismatch")
                    worst = max(worst,gap)
                obs.append(result)
            if (i+1)%10==0:
                print("views",i+1,"calls",len(obs),"elapsed",round(monotonic()-start,2))
    d = {k:np.array([a[k] for a in obs]) for k in obs[0]}
    d = {k:a.reshape(130,3,*a.shape[1:]) for k,a in d.items()}
    check(d)
    np.savez(out/"poses.npz",**d)
    work = dict(weight=POSE_SHA,modes=MODES,views=len(rows),calls=len(obs),max_gap=worst,
                seconds=seconds.tolist(),init_seconds=init,elapsed=monotonic()-start)
    dump(out/"work.json",work)
    print(work)
    seal(out,ver,parent=PAST)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("cache","past","models","out"):
        cli.add_argument(k,type=Path)
    capture(**vars(cli.parse_args()))
