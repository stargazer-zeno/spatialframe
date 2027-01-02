"""Lock single-image person choices from MQ204 CLIP encodings. No references.

python -B scripts/mq204_lock.py CAPTURE CAPTURE_PIN MQ203 MQ200 MQ198 NEW_DIR
Stores all four text-difference measurements in original eligible detector order.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic
import numpy as np
from mq203_select import pool,gather
from mq203_lock import HEADS
from mq204_mask import masks
from mq204_capture import (bank,code as previous,VISIBLE,validate,json_at,receipt,
                           require,table,same,dump,seal,sources,MODES)

ROUTES = ("center","largest","motion","skeleton","random","near","far")


def code():
    return previous()+sources("204_lock")


def differences(z):
    require(z.ndim==3 and z.shape[1:]==(4,3) and np.isfinite(z).all(),"four conditions")
    d = z[:,:,0]-z[:,:,1]
    near,far,first,last = d.T
    return np.stack((far-near,last-first,near,far),axis=1)


def choose(boxes,valid,d):
    require(d.shape==(int(valid.sum()),4) and len(boxes)==1+len(valid)
            and valid.dtype==bool and np.isfinite(d).all(),"pool")
    vals = np.zeros((len(valid),4))
    vals[valid] = d
    winners = [pool(boxes,v,valid) for v in vals.T]
    return [b[1] for b,_ in winners],[t[1] for _,t in winners]


def replay(path,rows,a,old,verify_masks=False):
    ids,why,occluded = [],[],[]
    offset = pixels = 0
    for i,row in enumerate(rows):
        part = slice(offset,offset+a["counts"][i])
        valid = a["valid"][part]
        meta = json_at(path/f"{i:03d}.json")
        f = table(path/f"{i:03d}.npz")
        require(meta["sha"]==row["sha"] and meta["number"]==i,"image index")
        same([q["person"] for q in meta["trace"]],np.flatnonzero(valid)+1)
        for rec in meta["trace"]:
            j = rec["person"]
            pixels += rec["pixels"]
            if verify_masks:
                idx = masks(rec["bounds"],a["points"][offset+j-1],i,j)
                require(rec["pixels"]==idx.shape[1] and rec["masks"]==[
                    sha256(m.astype("<i8").tobytes()).hexdigest() for m in idx],"mask indices")
        require(f["logits"].shape==(4*int(valid.sum()),3),"eligible")
        gap = validate((f["image"],f["text"],meta["scale"]),f["logits"])
        require(abs(gap-meta["gap"])<1e-8,"cosine")
        z = f["logits"].reshape(-1,4,3)
        occluded.append(z)
        picks,trace = choose(row["boxes"],valid,differences(z))
        ids.append(picks)
        why.append(trace)
        offset = part.stop
    chosen = np.vstack((old["ids"][[5,3,4]],np.array(ids).T))
    single = old["eligible"]==1
    same(single.sum(),16)
    require((chosen[:,single]==chosen[0,single]).all(),"invariant")
    same(gather(chosen,a["counts"],a["valid"]),chosen>0)
    pred = gather(chosen,a["counts"],a["pred"])
    same(pred[:3],old["pred"][[5,3,4]])
    result = dict(ids=chosen,counts=a["counts"],valid=a["valid"],eligible=old["eligible"],
                  native=a["logits"][a["valid"]],masked=np.concatenate(occluded),pred=pred)
    return result,why,pixels


def lock(path,pin,visible,before,past,out):
    t = monotonic()
    require(receipt(path,pin,previous())["parent"]==VISIBLE,"capture")
    require(tuple(json_at(path/"config.json")["modes"])==MODES,"order")
    rows,a,old = bank(visible,before,past)
    r,trace,n = replay(path,rows,a,old,True)
    work = dict(routes=ROUTES,heads=HEADS,views=len(rows),modes=MODES,eligible=len(r["masked"]),
                single=int((r["eligible"]==1).sum()),pixels_per_condition=n,
                usable=(r["ids"]>0).sum(1).tolist(),ties_new=(np.array(trace)=="tie").sum(0).tolist(),
                seconds=monotonic()-t)
    out.mkdir()
    np.savez(out/"selected.npz",**r)
    dump(out/"trace.json",trace)
    dump(out/"work.json",work)
    print(work)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("path","pin","visible","before","past","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    lock(**vars(p.parse_args()))
