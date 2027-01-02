"""Acquire the first 120 poses and reuse 16 locked views. No reference coordinates.

python -B scripts/mq190_capture.py CACHE RGB RGB_PIN PREVIOUS MODELS NEW_DIR [--shared]
All policies share the same detection order and one pose estimate per box.
"""
import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from PIL import Image
from mq33_inputs import WEIGHTS, verify_models
from mq33_backends import Instruments, versions
from mq33_routing import choose, suppressed, MAX_PEOPLE
from mq188_data import sources, write, require, receipt
from mq188_media import json_at
from mq189_capture import route, gpu_setup, seal, recover as prior, code as legacy, SIZE
from mq190_rgb import code as decoded, pixels, reload

PRIOR = "bc799b99e6f8f9a58cebd09e48dd6106615ae1e3319378378f49a3a608f53aeb"
ROUTES = ("frame","largest","first","central")


def code():
    return decoded()+legacy()+[PRIOR]+sources("190_capture")


def select(raw):
    r = route(raw)
    info,boxes = r["info"],list(map(tuple,r["boxes"]))
    pick = r["choices"]
    pick["central"] = list(choose("central","",dict(noun=None,cue="plain"),boxes,info))
    scores = {}
    for row in raw:
        b,_ = suppressed([row],"person",SIZE)
        if b:
            scores[b[0]] = max(row["score"],scores.get(b[0],0.))
    kept = [scores[tuple(k)] for k in boxes[1:]]
    require(kept==sorted(kept,reverse=True),"order")
    if info["people"]>MAX_PEOPLE:
        pick["first"] = [None,"person_overflow"]
    elif not kept:
        pick["first"] = [None,"no_person"]
    else:
        pick["first"] = [1,"ordered_tie" if kept.count(kept[0])>1 else "proposal"]
    return dict(**r,kept_scores=kept)


def validate(rows,hashes):
    require(len(rows)==len(hashes)==len(set(hashes))==136,"views")
    for i,r in enumerate(rows):
        require(r["i"]==i and r["sha"]==hashes[i] and r["evidence_verified"] is False,"order")
        for k,v in select(r["detections"]).items():
            require(r[k]==v,"policy")
        pts = np.asarray(r["joints"])
        require(pts.shape==(len(r["boxes"]),133,3) and np.isfinite(pts).all(),"joints")


def inherit(cache,previous):
    rows,_ = prior(cache,previous,PRIOR)
    return [dict(r,i=i)|select(r["detections"]) for i,r in enumerate(rows,120)]


def capture(cache,rgb,pin,previous,models,out,shared=False):
    version = code()
    old = inherit(cache,previous)
    hashes = reload(cache,rgb,pin)
    verify_models(models)
    torch,config = gpu_setup()
    packages = versions()
    prev = json_at(previous/"config.json")
    require(packages==prev["packages"] and config["seed"]==prev["seed"],"runtime match")
    out.mkdir()
    write(out/"config.json",dict(**config,shared=shared,packages=packages,weights=WEIGHTS))
    start = monotonic()
    tool = Instruments(models)
    init = monotonic()-start
    rows = []
    for i,h in enumerate(hashes):
        im = Image.fromarray(pixels(rgb/f"{i:03d}.rgb",h))
        t = monotonic()
        raw = tool.detect(im,"person")
        result = select(raw)
        dt = monotonic()-t
        if shared:
            sleep(dt*4)
        t = monotonic()
        pts = tool.joints(im,result["boxes"])
        rows.append(dict(i=i,sha=h,detections=raw,**result,joints=pts,detector_seconds=dt,
                         pose_seconds=monotonic()-t,evidence_verified=False))
        if (i+1)%8==0:
            print("observed",i+1,"elapsed",round(monotonic()-start,2),flush=True)
    work = dict(new=len(rows),reused=len(old),poses=sum(len(r["boxes"]) for r in rows),
                detector_seconds=sum(r["detector_seconds"] for r in rows),init_seconds=init,
                pose_seconds=sum(r["pose_seconds"] for r in rows),elapsed=monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    full = hashes+[r["sha"] for r in old]
    validate(rows+old,full)
    write(out/"observations.json",rows+old)
    write(out/"work.json",work)
    print(work)
    seal(out,version,parent=pin,hashes=full)


def recover(cache,rgb,previous,capture,pin):
    m = receipt(capture,pin,code())
    old = inherit(cache,previous)
    expected = reload(cache,rgb,m["parent"])+[r["sha"] for r in old]
    require(m["hashes"]==expected and json_at(capture/"config.json")["weights"]==WEIGHTS,"binding")
    rows = json_at(capture/"observations.json")
    validate(rows,expected)
    require(rows[120:]==old,"legacy")
    return rows


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","rgb","pin","previous","models","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    capture(**vars(cli.parse_args()))
