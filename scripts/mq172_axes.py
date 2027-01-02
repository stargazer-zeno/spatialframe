"""Project MQ172 camera, anatomical and 2D facing signals in double precision.

python -B scripts/mq172_axes.py INPUT PIN NEW_DIR --device cuda
Input is the sealed training archive. Per-frame observations stay local.
"""
import argparse
from pathlib import Path
import numpy as np
from mq172_input import digest, dump, loaded, require, PIN


def project(d, device):
    import torch
    if device == "cuda":
        require(torch.cuda.device_count() == 1, "one visible GPU")
    def tensor(k):
        return torch.as_tensor(d[k], device=device)
    ids = tensor("subject")
    e,k = tensor("E")[ids],tensor("K")[ids]
    raw = tensor("x")
    require(raw.dtype == e.dtype == k.dtype == torch.float64, "double precision")
    valid = tensor("ok") & torch.isfinite(raw).all(-1)
    x = torch.where(valid[...,None],raw,0.)
    delta = x[:,1]-x[:,0]
    u = x[:,3]-x[:,2]
    n = -e[:,:,2,:3]
    xyz = x[:,None] @ e[...,:3].transpose(-2,-1)+e[...,3].unsqueeze(-2)
    uvw = xyz @ k.transpose(-2,-1)
    z = xyz[...,2]
    uv = uvw[...,:2]/torch.where(z>0,z,1.)[...,None]
    box = valid[:,None] & (z>0) & ((uv>=0) & (uv<uv.new_tensor([3840,2160]))).all(-1)
    ankle = box[:,:,:2].all(-1)
    span = uv[:,:,1]-uv[:,:,0]
    c = z[:,:,0]-z[:,:,1]
    norm = lambda v: torch.linalg.vector_norm(v,dim=-1)
    dot = lambda a,b: (a*b).sum(-1)
    out = dict(c=c, ankle=ankle, spacing=norm(span), dx=span[...,0])
    axes = []
    for tag, j in (("hip",4),("shoulder",6)):
        w = x[:,j+1]-x[:,j]
        area = torch.linalg.cross(u,w)
        a = norm(area)
        ok = (valid[:,[2,3,j,j+1]].all(-1) & (norm(u)>=1.) & (norm(w)>=1.)
              & (a >= .1*norm(u)*norm(w)))
        f = torch.where(ok[:,None],area/a.clamp_min(1e-20)[:,None],0.)
        axes.append(f)
        b,s = dot(delta,f),dot(n,f[:,None])
        vertical = uv[:,:,3]-uv[:,:,2]
        across = uv[:,:,j+1]-uv[:,:,j]
        facing = vertical[...,1]*across[...,0]-vertical[...,0]*across[...,1]
        good = (box[:,:,[2,3,j,j+1]].all(-1) & (norm(vertical)>=1.) & (norm(across)>=1.))
        for field,value in dict(axis=ok,b=b,s=s,image=torch.where(good,facing,0.)).items():
            out[tag+"_"+field] = value
        if j == 4:
            out["lateral"] = dot(delta[:,None],f[:,None]-s[...,None]*n)
    out["cosine"] = dot(*axes)
    return {k:v.cpu().numpy() for k,v in out.items()}


def run(folder,pin,out,device):
    d = loaded(folder,pin)
    values = project(d,device)
    require(all(np.isfinite(v).all() for v in values.values()),"invalid projection")
    np.testing.assert_allclose(values["lateral"]+values["hip_s"]*values["c"],
                               np.broadcast_to(values["hip_b"][:,None],values["c"].shape),
                               rtol=0,atol=1e-6)
    out.mkdir()
    np.savez(out/"trace.npz",**values)
    dump(out/"seal.json", dict(source=pin,plan=PIN,code=digest(Path(__file__)),
         device=device, trace=digest(out/"trace.npz")))
    print("projected",values["c"].shape,device,digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),required=True)
    run(**vars(p.parse_args()))
