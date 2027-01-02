"""Verify MQ172 projections independently and summarize paired comparisons.

python -B scripts/mq172_audit.py INPUT AXES AXES_PIN NEW_DIR
Reads sealed local NPZ files. Exports aggregates and separate private clip tables.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq172_input import loaded, digest, dump, require, PIN
from mq172_stats import aggregate, setup

same = np.testing.assert_array_equal


def reference(d):
    """Homogeneous cameras, signed determinants and Gram areas, all on CPU."""
    ok = d["ok"] & np.isfinite(d["x"]).all(-1)
    x = np.where(ok[...,None], d["x"], 0.)
    e,k = d["E"][d["subject"]],d["K"][d["subject"]]
    n = -e[...,2,:3]
    a = np.concatenate((x,np.ones_like(x[...,:1])),axis=-1)
    hom = np.einsum("nvij,nkj->nvki", k@e, a)
    pos = hom[...,2]>0
    uv = hom[...,:2]/np.where(pos,hom[...,2],1.)[...,None]
    visible = ok[:,None] & pos & np.all((uv>=0)&(uv<[3840,2160]),axis=-1)
    u,delta = x[:,3]-x[:,2],x[:,1]-x[:,0]
    dot = lambda v,w: np.einsum("...i,...i->...",v,w)
    det = lambda *rows: np.linalg.det(np.stack(rows,axis=-2))
    dx,dy = np.moveaxis(uv[:,:,1]-uv[:,:,0],-1,0)
    c = dot(n,delta[:,None])
    z = dict(c=c,ankle=visible[:,:,0]&visible[:,:,1],spacing=np.hypot(dx,dy),dx=dx)
    vectors = []
    for tag,j in (("hip",4),("shoulder",6)):
        w = x[:,j+1]-x[:,j]
        q,r = dot(u,u),dot(w,w)
        area = np.sqrt(np.maximum(0,q*r-dot(u,w)**2))
        valid = ok[:,[2,3,j,j+1]].all(-1)&(q>=1)&(r>=1)&(area>=.1*np.sqrt(q*r))
        inv = valid/np.where(valid,area,1.)
        b = det(delta,u,w)*inv
        f = np.stack([det(u[:,ij],w[:,ij]) for ij in ([1,2],[2,0],[0,1])],axis=1)*inv[:,None]
        vectors.append(f)
        s = det(n,np.broadcast_to(u[:,None],n.shape),np.broadcast_to(w[:,None],n.shape))*inv[:,None]
        v,h = uv[:,:,3]-uv[:,:,2],uv[:,:,j+1]-uv[:,:,j]
        seen = visible[:,:,[2,3,j,j+1]].all(-1)&(dot(v,v)>=1)&(dot(h,h)>=1)
        z.update({tag+"_axis":valid,tag+"_s":s,tag+"_b":b,tag+"_image":np.where(seen,-det(v,h),0.)})
        if j==4:
            z["lateral"] = b[:,None]-s*c
    z["cosine"] = dot(*vectors)
    return z


def validate(z,ref):
    require(z.keys()==ref.keys(),"variable set")
    for key,v in ref.items():
        require(np.isfinite(z[key]).all() and np.isfinite(v).all(),key)
        if v.dtype==bool:
            same(v,z[key])
        else:
            eps = 1e-9 if key.endswith("_s") or key=="cosine" else 1e-6
            np.testing.assert_allclose(v,z[key],rtol=0,atol=eps,err_msg=key)
    for a,b in zip(setup(z),setup(ref)):
        if isinstance(a,dict):
            require(a.keys()==b.keys(),"set of strata")
            for k in a:
                same(a[k],b[k],err_msg=k)
        else:
            same(a,b)
    # MQ81 used 12 px and an absolute camera-depth gap of 100 mm.
    same([z["ankle"].sum(),(z["ankle"]&(z["spacing"]>=12)).sum(),
          (z["ankle"]&(z["spacing"]>=12)&(abs(z["c"])>=100)).sum()],[243291,235001,180516])


def count(d,z,scores,stride):
    """Independent primary denominator, predicted classes and view contingencies."""
    a,b = z["c"],z["hip_b"][:,None]
    main = (d["frame"][:,None]%stride==0)&z["ankle"]&z["hip_axis"][:,None]&(abs(a)>=100)&(abs(b)>=100)
    base = (a*b>0)
    signals = dict(camera=np.ones_like(a),hip=z["hip_s"],shoulder=z["shoulder_s"],
                   image_hip=z["hip_image"],image_shoulder=z["shoulder_image"])
    for method,t in signals.items():
        yes = (abs(t)>1e-9)&(a*t*b>0)
        no = (abs(t)>1e-9)&~yes
        m = scores["sections"]["main"]
        v = m["by_method"][method]
        same([m["n"],v["match"],v["wrong"],v["empty"],v["fixed"],v["lost"]],
             [np.count_nonzero(main&w) for w in (True,yes,no,~(yes|no),yes&~base,~yes&base)])
        same(sum(scores["groups"][method]["events"]),np.count_nonzero(main&no))
        label = np.select([yes,no],[1,2],default=0)
        for name,i,j in (("left_mid",0,1),("mid_right",1,2),("left_right",0,2)):
            pair = main[:,i]&main[:,j]
            cross = np.bincount((label[:,i]*3+label[:,j])[pair],minlength=9).reshape(3,3)
            r = scores["paired"][name]["by_method"][method]
            same([r[k] for k in ("both","one","neither","missing")],
                 [cross[1,1],cross[1,2]+cross[2,1],cross[2,2],cross[0].sum()+cross[1:,0].sum()])
    s = z["hip_s"]
    conflict = main&(abs(s)>1e-9)&(a*s*b<0)
    expected = abs(b)+abs(s*a)
    np.testing.assert_allclose(abs(z["lateral"][conflict]),expected[conflict],rtol=0,atol=1e-6)
    same(np.count_nonzero(conflict&(abs(s)<.5)),scores["sections"]["side"]["by_method"]["hip"]["wrong"])
    return dict(frame_times=int(main.any(1).sum()),observations=int(main.sum()),
                opposed_transverse=int(conflict.sum()),pair_tables=15,primary_tables=5)


def audit(folder,axes,pin,out):
    require(digest(axes/"seal.json")==pin,"projection seal")
    m = json.loads((axes/"seal.json").read_text())
    require(m["plan"]==PIN and m["code"]==digest(Path(__file__).with_name("mq172_axes.py"))
            and m["trace"]==digest(axes/"trace.npz"),"projection identity")
    d = loaded(folder,m["source"])
    with np.load(axes/"trace.npz",allow_pickle=False) as f:
        z = dict(f)
    ref = reference(d)
    validate(z,ref)
    results,clips = {},{}
    checks = dict(device=m["device"],plan=PIN,reference_fields=len(ref),frames=len(d["frame"]))
    for key,stride in (("all",1),("seconds",50)):
        results[key],clips[key] = aggregate(d,z,stride)
        checks[key] = count(d,ref,results[key],stride)
    out.mkdir()
    for k,value in (("results",results),("clips",clips)):
        with (out/(k+".json")).open("x") as stream:
            json.dump(value,stream,sort_keys=True,separators=(",",":"),allow_nan=False)
            stream.write("\n")
    dump(out/"check.json",checks)
    print(checks)
    dump(out/"seal.json",dict(source=pin,**{k:digest(out/(k+".json")) for k in ("results","clips","check")},
                              code=digest(Path(__file__)),stats=digest(Path(__file__).with_name("mq172_stats.py"))))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("axes",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    audit(**vars(p.parse_args()))
