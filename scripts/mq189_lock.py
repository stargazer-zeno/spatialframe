"""Freeze the four crossed measurements per automatic route without target signs.

python -B scripts/mq189_lock.py RUNS MEASURE MEASURE_PIN NEW_DIR [--shared]
Use the held-person weights. Shared GG rows are computed once.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from mq180_data import sign, receipt
from mq185_apply import infer, HEADS
from mq185_data import WEIGHTS
from mq186_check import held, cpu
from mq188_data import sources, write, array, same, require
from mq189_capture import gpu_setup, seal
from mq189_measure import code as measured, SENSORS

CELLS = ((0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(2,2))
NAMES = HEADS+("A",)
ORDER = ("GG","PG","GP","PP")


def code():
    return measured()+[WEIGHTS]+sources("181_check","185_apply","185_check","186_check","189_lock")


def decisions(scores,valid,ankle):
    require(scores.shape==(*valid.shape,len(HEADS)) and ankle.shape==valid.shape,"axes")
    return np.concatenate((sign(scores)*valid[...,None],ankle[...,None]),-1)


def crossed(a):
    i,j = np.array(CELLS).T
    x = np.repeat(a["x"][i,None],2,axis=1)
    good = np.repeat(a["good"][i,None],2,axis=1)
    s = a["stable"][j].transpose(0,2,1,3)
    require(x.shape==(7,2,16,16) and s.shape==(7,2,16,4)
            and np.isin(s,[-1,0,1]).all(),"dimensions")
    return x,good,s[...,:2],s[...,2]


def consistency(pred,good,bits):
    for i,(p,q) in enumerate(CELLS):
        same(pred[i,...,:2],pred[CELLS.index((p,0)),...,:2])
        same(pred[i,...,-1],pred[CELLS.index((0,q)),...,-1])
        same(pred[i,0,:,:2],pred[i,1,:,:2])
    same(pred[~good,:-1],0)
    missing = ~(bits!=0).any(-1)
    same(pred[missing,2:8],np.repeat(pred[missing,0:1],6,axis=-1))


def predict(torch,x,bits,params,device):
    with torch.inference_mode():
        def tensor(a):
            return torch.as_tensor(a,dtype=torch.float64,device=device)
        a,b = x.reshape(-1,16),bits.reshape(-1,2)
        z = infer(torch,tensor(a),tensor(b),*map(tensor,params))[0].cpu().numpy()
        ref = cpu(a,b,params)[0]
        np.testing.assert_allclose(z,ref,atol=1e-8,rtol=0)
        same(sign(z),sign(ref))
        return z.reshape(*x.shape[:-1],len(HEADS)),float(abs(z-ref).max())


def lock(root,measure,pin,out,shared=False):
    version = code()
    receipt(measure,pin,measured())
    x,good,bits,ankle = crossed(array(measure/"observations.npz"))
    params = held(root,1)
    torch,config = gpu_setup()
    start = time.monotonic()
    z,gap = predict(torch,x,bits,params,"cuda")
    elapsed = time.monotonic()-start
    if shared:
        time.sleep(4*elapsed)
    pred = decisions(z,good,ankle)
    consistency(pred,good,bits)
    out.mkdir()
    np.savez(out/"blind.npz",margin=z,pred=pred)
    summary = dict(cells=CELLS,sensors=SENSORS,heads=NAMES,fold=1,windows=[22,11],
                   margins=z.size,comparison_gap=gap,sign_disagreements=0,seconds=elapsed,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"config.json",dict(**config,shared=shared))
    write(out/"summary.json",summary)
    print(summary)
    seal(out,version,parent=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","measure","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    lock(**vars(p.parse_args()))
