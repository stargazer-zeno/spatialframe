"""Validate training clip identity, timestamps and projected joints on two views.

python -B scripts/mq186_data.py RAW PARTS RUNS VIDEO_JSON NEW_PANEL
The alignment plot stays local. Only sampled RGB hashes and 2D points go to capture.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import numpy as np
from mq186_video import get, VIEWS, PLAN, PIN, digest, dump, require
from mq81_views import load_data, SEAL
from mq172_input import loaded
from mq180_data import prepare, same, INPUT, receipt
from mq184_data import versions as train
from mq185_data import TRAIN, run, array

SAMPLE = (0,50,100,150)
CAM = (0,2)
SIZE = (3840,2160)


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,SEAL,INPUT,TRAIN]+[digest(Path(__file__).with_name("mq"+k+".py")) for k in
        ("81_data","81_views","172_input","180_data","184_data","185_data","186_video","186_data")]


def validate_pts(times,unit,n):
    require(len(times)==n and all(v is not None for v in times) and unit>0,"time records")
    rel = np.asarray(times,dtype=np.int64)-times[0]
    err = abs(rel*float(unit)-np.arange(n)/50)
    require(np.all(np.diff(rel)>0) and np.all(err<=float(unit)/2+1e-10),"timestamps")
    return float(err.max())


def decode(buf,number,indices):
    import av
    frames,pts = [],[]
    with av.open(io.BytesIO(buf)) as f:
        require(len(f.streams.video)==1,"video track count")
        s = f.streams.video[0]
        s.thread_count = 2
        unit = s.time_base
        require(s.average_rate==50 and s.sample_aspect_ratio in (None,1) and
                (s.width,s.height)==SIZE,"format")
        for i,p in enumerate(f.decode(video=0)):
            require(i<number and (p.width,p.height)==SIZE and p.rotation==0 and
                    p.time_base==unit,"video frame")
            pts.append(p.pts)
            if i in indices:
                frames.append(p.to_ndarray(format="rgb24"))
        gap = validate_pts(pts,unit,number)
        require(len(frames)==len(indices),"selected count")
        info = dict(count=len(pts),format=s.codec_context.name,size=SIZE,
                    start=pts[0],end=pts[-1],unit=str(unit),fps=50,max_error_s=round(gap,12))
    return frames,info


def frames(raw,parts,video):
    data,meta = get(raw,parts,False)
    require(meta==json.loads(video.read_bytes()),"archive evidence")
    clips,stats = zip(*(decode(b,188,SAMPLE) for b in data),strict=True)
    for k in ("unit","start","end","count","size"):
        require(stats[0][k]==stats[1][k],"synchronization")
    imgs = [a for pair in zip(*clips,strict=True) for a in pair]
    hashes = [sha256(a.tobytes()).hexdigest() for a in imgs]
    require(len(set(hashes))==len(imgs)==8,"distinct frames")
    return imgs,hashes,stats


def project(points,K,E):
    xyz = np.einsum("vij,nkj->nvki",E[:,:,:3],points)+E[None,:,None,:,3]
    uvw = xyz@K.transpose(0,2,1)
    require((uvw[...,2]>0).all(),"behind camera")
    return uvw[...,:2]/uvw[...,2,None]


def pose(root):
    a = load_data(run(root,"81_views")/"data")
    b = loaded(run(root,"172_axis")/"input",INPUT)
    for k in ("K","E","clip","frame","subject"):
        same(a[k],b[k])
    ids = np.flatnonzero(a["clip"]==0)
    same(a["frame"][ids],np.arange(188))
    same(a["subject"][ids],0)
    ix = ids[list(SAMPLE)]
    same(a["x"][ix,:2],b["x"][ix,:2])
    require(a["ok"][ix].all() and b["ok"][ix].all(),"reference joints")
    xyz = np.concatenate([b["x"][ix,6:8],b["x"][ix,4:6],a["x"][ix,2:4],a["x"][ix,:2]],1)
    uv = project(xyz,a["K"][0,list(CAM)],a["E"][0,list(CAM)])
    require(((uv>=0)&(uv<SIZE)).all(),"image bounds")
    x,good,_,_ = prepare(uv,np.ones(uv.shape[:-1],bool))
    require(good.all(),"degenerate torso")
    old = run(root,"184_noise")/"panel"
    receipt(old,TRAIN,train())
    with np.load(old/"train.npz",allow_pickle=False) as f:
        same(f["subject"][ix],0)
        ref = f["x"][ix][:,CAM]
    np.testing.assert_allclose(x,ref,atol=1e-11,rtol=0)
    return uv.reshape(8,8,2),x.reshape(8,16),float(abs(ref-x).max())


def chart(imgs,uv,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,4,figsize=(13,7))
    for i,(image,xy) in enumerate(zip(imgs,uv,strict=True)):
        ax = axes[i%2,i//2]
        center = xy.mean(0)
        r = max(np.ptp(xy,axis=0))*.86
        u,v = np.maximum(0,center-r).astype(int)
        w,h = np.minimum(SIZE,center+r).astype(int)
        ax.imshow(image[v:h,u:w],extent=(u-.5,w-.5,h-.5,v-.5))
        for j,color in enumerate(("cyan","orange")):
            ax.plot(*xy[j::2].T,color=color,marker="o",ms=3,lw=1)
        ax.axis("off")
        ax.set_title(f"{VIEWS[i%2]}   /   frame {SAMPLE[i//2]}")
    fig.suptitle("Reference projections    •    cyan = anatomical left    /    orange = anatomical right")
    fig.tight_layout()
    fig.savefig(path,dpi=100)
    plt.close(fig)


def create(raw,parts,root,video,out):
    import av
    code = versions()
    imgs,hashes,info = frames(raw,parts,video)
    uv,x,gap = pose(root)
    meta = json.loads(video.read_bytes())
    support = dict(frames=SAMPLE,views=VIEWS,info=info,images=len(imgs),av=av.__version__,
                   normalized_gap=gap,prefix=meta["bytes"],whole_archive=False,
                   member_bytes=[d["size"] for d in meta["members"]])
    out.mkdir()
    chart(imgs,uv,out/"alignment.png")
    np.savez(out/"points.npz",uv=uv,x=x)
    dump(out/"frames.json",hashes)
    dump(out/"support.json",support)
    dump(out/"seal.json",dict(video=digest(video),code=code,
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(support)
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","root","video","out"):
        p.add_argument(k,type=Path)
    create(**vars(p.parse_args()))
