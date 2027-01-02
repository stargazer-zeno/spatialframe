"""Check depth maps independently and lock the single held-person readout.

python -B scripts/mq187_check.py RUNS RUN PANEL_PIN GPU_PIN NEW_DIR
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
from mq187_data import (ORDER, CAM, SIZE, run, receipt, array, dump, digest, versions,
                        same, require, TRAIN, train)
from mq187_capture import code, recover
from mq186_check import held


def sources():
    return code()+[WEIGHTS]+[digest(Path(__file__).with_name("mq"+k+".py"))
          for k in ("183_check","185_apply","185_check","186_check","187_check")]


def verify(root,folder,pin,gpu,out):
    panel,cap = folder/"panel",folder/"capture"
    receipt(panel,pin,versions())
    top = receipt(cap,gpu,code())
    require(top["parent"]==top["key"]["panel"]==pin,"capture pin")
    ledger = json.loads((cap/"clips.json").read_bytes())
    metrics = json.loads((cap/"work.json").read_bytes())
    data = array(panel/"points.npz")
    trace = array(cap/"trace.npz")
    offset = 0
    for ordinal in ORDER:
        shard = recover(folder/"capture-clips",ordinal,top["key"])
        require(shard is not None and ledger[str(ordinal)]==dict(name=shard.name,
                pin=digest(shard/"seal.json")),"shard")
        part = array(shard/"trace.npz")
        uv = data["uv"][(data["clip"]==ordinal).repeat(2),4:8]
        for name,values in trace.items():
            same(part[name],values[offset:offset+len(uv)])
        for i,xy in enumerate(uv):
            m = array(shard/f"pair{i}.npz")
            require(m["depth"].shape==(2,SIZE[1],SIZE[0]) and (m["f"]>0).all(),"raster")
            independent,_ = reference(m["depth"],xy)
            for name,value in independent.items():
                if name=="relative":
                    np.testing.assert_allclose(value[:2],trace[name][offset+i],atol=1e-13,rtol=1e-13)
                else:
                    same(value[:2],trace[name][offset+i])
        offset += len(uv)
        print("recount",ordinal,offset,flush=True)
    require(offset==112,"coverage")
    prev = run(root,"184_noise")
    receipt(prev/"panel",TRAIN,train())
    ev = array(prev/"panel/eval.npz")
    rows = np.flatnonzero(np.isin(ev["clip"],ORDER)&(ev["frame"]%50==0))
    same(rows,data["rows"])
    for k in ("clip","frame"):
        same(ev[k][rows],data[k])
    with np.load(prev/"panel/train.npz",allow_pickle=False) as f:
        same(f["subject"][rows],0)
        baseline = f["x"][rows][:,CAM].reshape(-1,16)
    x = data["x"]
    np.testing.assert_allclose(baseline,x,atol=1e-11,rtol=0)
    params = held(root,0)
    bits = trace["stable"][:,0,:2]
    raw_bits = trace["signs"][:,0,0,:2]
    z = cpu(x,bits,params)[0]
    only = cpu(x,raw_bits,params)[0]
    none = cpu(x,np.zeros_like(bits),params)[0]
    same(none[:,:2],z[:,:2])
    same(none[:,2:],np.repeat(none[:,:1],6,axis=1))
    before = ev["held"][rows][:,CAM].reshape(-1,2)
    np.testing.assert_allclose(z[:,:2],before,atol=1e-8,rtol=0)
    same(sign(z[:,:2]),sign(before))
    require(z.shape==(112,8) and np.isfinite(z).all(),"margins")
    out.mkdir()
    np.savez(out/"locked.npz",rows=rows,windows=trace["stable"],z=trace["signs"],margin=z,original=only[:,2],bits=bits,
             raw_bits=raw_bits,direct=trace["stable"][:,0,2],raw_direct=trace["signs"][:,0,0,2])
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
