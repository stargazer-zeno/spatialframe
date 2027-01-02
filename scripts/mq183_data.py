"""Prepare MQ183 depth windows and a separate training alignment ledger.

python -B scripts/mq183_data.py RUNS NEW_PANEL
Only point windows are passed to the GPU. No answer or score archive is needed.
"""
import argparse
from pathlib import Path
import numpy as np
from mq81_data import require, dump, digest
from mq180_data import receipt

PLAN = Path(__file__).resolve().parents[1]/"reports/mq183_signs/protocol.md"
PIN = "8fe497349f146e192668628752b0a207af398c16805610b10749e49ee246a48f"
PANEL = "abb086d4f4107d91746b62f4d177440a1181decdd44de477b1eac59ceca7f5d2"
CONFIGS = ("main","half","double","inset")
same = np.testing.assert_array_equal


def versions():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,PANEL]+[digest(Path(__file__).with_name("mq"+name+".py"))
        for name in ("173_geometry","173_capture","174_capture","181_data","183_data")]


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def frames(root):
    """Read only whitelisted fields in their original person and view order."""
    from mq181_data import TAGS, PRIOR, versions as prior, run, seal, load, BOX, SPLIT
    from mq173_capture import REV, SNAP, ENGINE
    panel = run(root,"181_transfer")/"panel"
    receipt(panel,PANEL,prior())
    for q,tag in enumerate(TAGS):
        prev = run(root,tag)
        src = load(prev/"blind/seal.json",PRIOR[q])
        seal(prev/"panel",src["panel"])
        with np.load(panel/(tag+".npz"),allow_pickle=False) as f:
            d = {k:f[k] for k in ("sha","uv","main","group","category","unlinked","ok","sides")}
        with np.load(prev/"panel/panel.npz",allow_pickle=False) as orig:
            same(orig["sha"],d["sha"])
            same(orig["joints"][...,:2],d["uv"][:,:4])
            same(orig["group"],d["group"])
            same(orig["category"],d["category"])
            same(orig["main"] if q else np.arange(67),d["main"])
            size = orig["size"]
            if q:
                same(~orig["shared"][d["main"]],d["unlinked"])
        require(d["ok"].all(),"eight points")
        j = 0
        for part,rows in (BOX if q else SPLIT).items():
            meta = seal(prev/part,src[part])
            env = meta["env"]
            require(meta["part"]==part and env["input_digest"]==digest(prev/"panel/requests.json")
                    and env["revision"]==REV and env["snapshot"]==SNAP and env["engine"]==digest(ENGINE),
                    "historical depth")
            for i in rows:
                require(i==j,"shard order")
                v = read(prev/part/f"{i:03}.npz")
                z = v["depth"]
                require(z.dtype==np.float32 and z.shape==(2,*size[j,::-1]) and
                        np.isfinite(v["f"]).all() and (v["f"]>0).all(),"raster")
                index = d["main"][j]
                yield z,dict(q=q,order=j,group=d["group"][index],category=d["category"][index],
                             unlinked=d["unlinked"][j],xy=d["uv"][j,4:8],sha=d["sha"][index],
                             old=d["sides"][j,:,0],size=size[j])
                j += 1
        require(j==(18 if q else 67),"panel length")


def boxes(xy,size):
    w,h = map(int,size)
    require(xy.shape==(4,2) and np.isfinite(xy).all() and ((xy>=0)&(xy<size)).all(),"joints")
    rows = []
    for i,scale in enumerate((.01,.005,.02,.01)):
        points = xy if i!=3 else .75*xy+.25*xy[[2,3,0,1]]
        r = max(1,round(scale*min(w,h)))
        buf = []
        for u,v in points:
            x,y = min(w-1,round(u)),min(h-1,round(v))
            buf.append([max(0,y-r),min(h,y+r+1),max(0,x-r),min(w,x+r+1)])
        rows.append(buf)
    return np.asarray(rows,int)


def extract(z,bounds):
    """Crops in condition, original/reflected view, knee L/R, ankle L/R order."""
    for coords in bounds:
        for grid in (z[0],z[1,:,::-1]):
            for top,bottom,left,right in coords:
                yield grid[top:bottom,left:right].flatten()


def create(root,out):
    code = versions()
    pixels,ledger = [],[]
    for depth,row in frames(root):
        row["bounds"] = boxes(row["xy"],row["size"])
        pixels.extend(extract(depth,row["bounds"]))
        ledger.append(row)
    info = {k:np.array([s[k] for s in ledger]) for k in ledger[0]}
    sizes = np.array(list(map(len,pixels)))
    require(len(ledger)==85 and sizes.min()>0 and len(sizes)==85*4*2*4,"window count")
    data = np.full((len(sizes),sizes.max()),np.inf,dtype=np.float32)
    for row,window in zip(data,pixels,strict=True):
        row[:len(window)] = window
    stats = dict(requests=85,views=170,windows=len(sizes),range=[int(sizes.min()),int(sizes.max())],
                 configs=CONFIGS,support=[])
    for j,total,clusters in ((0,67,54),(1,18,13)):
        m = info["q"]==j
        same([m.sum(),len(set(info["group"][m]))],[total,clusters])
        stats["support"].append(dict(n=total,groups=clusters))
    same((info["unlinked"]&(info["q"]==1)).sum(),8)
    out.mkdir()
    np.savez(out/"windows.npz",pixels=data,sizes=sizes)
    np.savez(out/"ledger.npz",**info)
    dump(out/"support.json",stats)
    dump(out/"seal.json",dict(code=code,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("panel",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    create(**vars(p.parse_args()))
