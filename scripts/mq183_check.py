"""Recalculate MQ183 from the original depth rasters on CPU.

python -B scripts/mq183_check.py RUNS PANEL PANEL_PIN RUN GPU_PIN NEW_JSON
The reflected image is indexed directly using reversed column endpoints.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq173_geometry import sample, signed
from mq183_data import frames, read, same, receipt, versions, dump, require
from mq183_measure import code


def reference(z,xy):
    height,width = z.shape[1:]
    med = np.empty((4,2,4),float)
    bins = np.empty((4,4,4),int)
    for i,fraction in enumerate([.01,.005,.02,.01]):
        r = max(1,int(np.rint(min(height,width)*fraction)))
        pts = xy if i!=3 else xy+(xy[[2,3,0,1]]-xy)*.25
        for j,pt in enumerate(pts):
            x,y = np.minimum(np.rint(pt).astype(int),[width-1,height-1])
            u,v = max(0,x-r),min(x+r+1,width)
            a,b = max(0,y-r),min(y+r+1,height)
            bins[i,j] = a,b,u,v
            med[i,0,j] = np.median(z[0,a:b,u:v])
            med[i,1,j] = np.median(z[1,a:b,width-v:width-u])
            if i==0:
                for k,img in enumerate([z[0],z[1,:,::-1]]):
                    old = sample(img,pt)
                    val = med[i,k,j]
                    require((old is None and not 1e-4<val<1e4) or val==old,"historical sampling")
    signs = np.zeros(med.shape,int)
    valid = np.zeros_like(signs,bool)
    rel,gap = np.zeros_like(med),np.zeros_like(med)
    for i,j,k in np.ndindex(signs.shape):
        a,b = ((2,0),(3,1),(2,3),(0,1))[k]
        x,y = med[i,j,[a,b]]
        if 1e-4<x<1e4 and 1e-4<y<1e4:
            valid[i,j,k] = True
            gap[i,j,k] = x-y
            rel[i,j,k] = abs(x-y)/np.mean([x,y])
            signs[i,j,k] = signed(float(x-y))
    stable = np.where(signs[:,0]*signs[:,1]==1,signs[:,0],0)
    return dict(depth=med,valid=valid,gap=gap,relative=rel,signs=signs,stable=stable),bins


def verify(root,panel,pin,run,gpu,out):
    receipt(panel,pin,versions())
    require(receipt(run,gpu,code())["parent"]==pin,"panel")
    obs = read(run/"trace.npz")
    d = read(panel/"ledger.npz")
    count = 0
    for z,row in frames(root):
        expected,bins = reference(z,row["xy"])
        for key,value in expected.items():
            if key=="relative":
                np.testing.assert_allclose(value,obs[key][count],rtol=1e-14,atol=1e-15)
            else:
                same(value,obs[key][count])
        same(d["bounds"][count],bins)
        for key in row:
            same(row[key],d[key][count])
        same(row["old"],expected["signs"][0,:,2])
        count += 1
    require(count==len(obs["stable"])==85,"scope")
    result = dict(requests=count,medians=int(obs["depth"].size),signs=int(obs["signs"].size),
                  stable=int(obs["stable"].size),historical_ankles=count*2,disagreements=0,
                  gpu=json.loads((run/"work.json").read_bytes()))
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("root",Path),("panel",Path),("pin",str),("run",Path),("gpu",str),("out",Path)):
        p.add_argument(k,type=t)
    verify(**vars(p.parse_args()))
