"""Check depth maps independently and lock the single held-person readout.

python -B scripts/mq186_check.py RUNS RUN PANEL_PIN GPU_PIN NEW_DIR
No reference signs are used for prediction. Reference checks are performed after capture.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq183_check import reference
from mq185_data import parameters, WEIGHTS
from mq185_check import cpu, HEADS
from mq180_data import sign
from mq186_data import (SAMPLE, CAM, SIZE, run, receipt, array, dump, digest, versions,
                        same, require, TRAIN, train)
from mq186_capture import code


def sources():
    return code()+[WEIGHTS]+[digest(Path(__file__).with_name("mq"+k+".py"))
          for k in ("183_check","185_apply","185_check","186_check")]


def held(root,subject):
    require(0<=subject<13,"held index")
    return [a[subject:subject+1] for a in parameters(root)]


def verify(root,folder,pin,gpu,out):
    panel,cap = folder/"panel",folder/"capture"
    receipt(panel,pin,versions())
    require(receipt(cap,gpu,code())["parent"]==pin,"capture pin")
    metrics = json.loads((cap/"work.json").read_bytes())
    data = array(panel/"points.npz")
    trace = array(cap/"trace.npz")
    for i,xy in enumerate(data["uv"][:,4:8]):
        m = array(cap/f"pair{i}.npz")
        require(m["depth"].shape==(2,SIZE[1],SIZE[0]) and (m["f"]>0).all(),"raster")
        independent,_ = reference(m["depth"],xy)
        for name,value in independent.items():
            if name=="relative":
                np.testing.assert_allclose(value[0],trace[name][i],atol=1e-13,rtol=1e-13)
            else:
                same(value[0],trace[name][i])
    prev = run(root,"184_noise")
    receipt(prev/"panel",TRAIN,train())
    ev = array(prev/"panel/eval.npz")
    rows = np.flatnonzero((ev["clip"]==0)&np.isin(ev["frame"],SAMPLE))
    same(ev["frame"][rows],SAMPLE)
    with np.load(prev/"panel/train.npz",allow_pickle=False) as f:
        same(f["subject"][rows],0)
        baseline = f["x"][rows][:,CAM].reshape(8,16)
    x = data["x"]
    np.testing.assert_allclose(baseline,x,atol=1e-11,rtol=0)
    params = held(root,0)
    bits = trace["stable"][:,:2]
    raw_bits = trace["signs"][:,0,:2]
    z = cpu(x,bits,params)[0]
    only = cpu(x,raw_bits,params)[0]
    none = cpu(x,np.zeros_like(bits),params)[0]
    same(none[:,:2],z[:,:2])
    same(none[:,2:],np.repeat(none[:,:1],6,axis=1))
    before = ev["held"][rows][:,CAM].reshape(8,2)
    np.testing.assert_allclose(z[:,:2],before,atol=1e-8,rtol=0)
    same(sign(z[:,:2]),sign(before))
    require(z.shape==(8,8) and np.isfinite(z).all(),"margins")
    out.mkdir()
    np.savez(out/"locked.npz",rows=rows,margin=z,original=only[:,2],bits=bits,
             raw_bits=raw_bits,direct=trace["stable"][:,2],raw_direct=trace["signs"][:,0,2])
    rec = dict(heads=HEADS,held_subject_index=0,images=len(z),medians=int(trace["depth"].size),
               signs=int(trace["signs"].size),stable=int(trace["stable"].size),
               base_gap_mm=float(abs(z[:,:2]-before).max()),both_missing_checks=int(none[:,2:].size),
               gpu=metrics,disagreements=0)
    dump(out/"recount.json",rec)
    dump(out/"seal.json",dict(panel=pin,capture=gpu,code=sources(),
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(rec)
    print("blind",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,t in (("root",Path),("folder",Path),("pin",str),("gpu",str),("out",Path)):
        p.add_argument(key,type=t)
    verify(**vars(p.parse_args()))
