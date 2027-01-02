"""Validate 8 training clips and create local alignment sheets and 2D inputs.

python -B scripts/mq187_data.py RAW PARTS RUNS VIDEO_JSON NEW_PANEL
Use frames() to repeat the same decode on the acquisition host.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import numpy as np
from mq187_video import walk, Prefix, ORDER, VIEWS, PLAN, PIN, digest, dump, require
from mq186_data import (load_data, loaded, prepare, same, receipt, run, train, TRAIN, INPUT,
                        CAM, SIZE, array, project, validate_pts, versions as previous)


def versions():
    return previous()+[PIN,digest(Path(__file__)),digest(Path(__file__).with_name("mq187_video.py"))]


def decode(buf,number,indices):
    import av
    frames,pts = [],[]
    with av.open(io.BytesIO(buf)) as f:
        require(len(f.streams.video)==1,"video track count")
        s = f.streams.video[0]
        s.thread_count = 2
        unit = s.time_base
        require(s.sample_aspect_ratio in (None,1) and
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
                    average_rate=str(s.average_rate),ticks=pts,
                    start=pts[0],end=pts[-1],unit=str(unit),fps=50,max_error_s=round(gap,12))
    return frames,info


def synced(stats):
    for k in ("unit","ticks","count","size"):
        require(stats[0][k]==stats[1][k],"synchronization")


def frames(raw,parts,video,counts,skip=()):
    meta = json.loads(video.read_bytes())
    reader = Prefix(parts)
    for i,data,_ in walk(raw,parts,reader,meta):
        if i in skip:
            continue
        n = counts[i-1]
        sample = list(range(0,n,50))
        clips,stats = zip(*(decode(b,n,sample) for b in data),strict=True)
        synced(stats)
        imgs = [a for pair in zip(*clips,strict=True) for a in pair]
        hashes = [sha256(a.tobytes()).hexdigest() for a in imgs]
        require(len(imgs)==2*len(sample)==len(set(hashes)),"distinct frames")
        yield i,imgs,dict(hashes=hashes,stats=stats,sample=sample)


def pose(root):
    a = load_data(run(root,"81_views")/"data")
    b = loaded(run(root,"172_axis")/"input",INPUT)
    for k in ("K","E","clip","frame","subject"):
        same(a[k],b[k])
    counts,chosen = [],[]
    for i in ORDER:
        ids = np.flatnonzero(a["clip"]==i)
        same(a["frame"][ids],np.arange(len(ids)))
        same(a["subject"][ids],0)
        counts.append(len(ids))
        chosen.extend(ids[::50])
    ix = np.asarray(chosen)
    require(len(ix)==56,"panel")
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
    points = dict(uv=uv.reshape(-1,8,2),x=x.reshape(-1,16),rows=ix,
                  clip=a["clip"][ix],frame=a["frame"][ix],counts=np.asarray(counts))
    return points,float(abs(ref-x).max())


def chart(imgs,uv,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,len(imgs)//2,figsize=(len(imgs)*1.15,5),squeeze=False)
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
        ax.set_title(f"{VIEWS[i%2]}   /   frame {50*(i//2)}")
    fig.suptitle("Reference projections    •    cyan = anatomical left    /    orange = anatomical right")
    fig.tight_layout()
    fig.savefig(path,dpi=100)
    plt.close(fig)


def create(raw,parts,root,video,out):
    import av
    code = versions()
    data,gap = pose(root)
    meta = json.loads(video.read_bytes())
    out.mkdir()
    ledger,clips = {},[]
    for i,imgs,info in frames(raw,parts,video,data["counts"].tolist()):
        ledger[str(i)] = info
        mask = data["clip"]==i
        same(data["frame"][mask],info["sample"])
        chart(imgs,data["uv"][mask.repeat(2)],out/f"clip{i}.png")
        cam = [{k:v for k,v in row.items() if k!="ticks"} for row in info["stats"]]
        clips.append(dict(index=i,frames=info["sample"],info=cam,
                     members=[r["size"] for r in meta["members"][str(i)]]))
        print("clip",i,"images",len(imgs),"frames",cam[0]["count"],flush=True)
    require(sum(len(d["hashes"]) for d in ledger.values())==112,"panel length")
    support = dict(views=VIEWS,images=112,clips=clips,av=av.__version__,normalized_gap=gap,
                   prefix=meta["bytes"],extra_blocks=len(meta["extra"]),whole_archive=False)
    np.savez(out/"points.npz",**data)
    dump(out/"frames.json",ledger)
    dump(out/"support.json",support)
    dump(out/"seal.json",dict(video=digest(video),code=code,
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","root","video","out"):
        p.add_argument(k,type=Path)
    create(**vars(p.parse_args()))
