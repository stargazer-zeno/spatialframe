"""Freeze MQ173 training images, original decisions and pose features without labels.

python -B scripts/mq173_roster.py RUNS NEW_DIR
Build a private image-only request file and separate decision inputs.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq30_data import plan
from mq31_chains import extract, select
from mq33_inputs import image
from mq77_inputs import load, seal
from mq77_policy import require
from mq79_prepare import parse
from mq79_axis import stable
from mq150_data import run, sealed, MIRROR, same, array
from mq161_evidence import depth_bank
from mq169_compat import CAP, find, TRAIN
from mq170_lock import roster, samples

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq173_rgb/protocol.md"
PIN = "2c76c221dc59905af26716b2f49488d72ec539adbaba572d544fe6a1b4c24d4d"


def freeze(root, out):
    require(digest(PROTOCOL)==PIN,"protocol")
    z,d,_ = roster(root)
    ix,_ = samples(root,z)
    accepted = set(ix)
    q,_,_,_ = plan(run(root,"16_body"))
    _,routes,votes = sealed(run(root,"138_integrated"),MIRROR)
    same(votes["D"],d)
    ledger = depth_bank(root)
    lower,_ = find(root.glob("*_mq33_full/data"),CAP)
    pose = {r["sha"]:r for r in read(lower/"raw.jsonl")}
    base = run(root,"79_axis")/"data"
    by_sha = {k:i for i,k in enumerate(z["sha"])}
    requests, rows, all_rows = [],[],[]
    for j,(im,meta) in enumerate(zip(load(base/"images.json"),load(base/"pair.json"),strict=True)):
        key = im["sha"]
        i = by_sha[key]
        public = q[z["ids"][i]]
        size,xy,old,h,pol = ledger[key]
        require(Path(im["name"]).name==im["name"] and size==im["size"],"image identity")
        image(im)
        axis,s,category = parse(public["question"])
        same([axis,s],[meta["axis"],meta["sign"]])
        require(public["sha"]==key and meta["category"]==category and s==pol,"request")
        frame = pose[key]
        joints = frame["joints"][0]
        middle = select(extract(joints,size,"coco133"),size,z["part"][i],"middle")[0]
        same(xy,sorted(middle))
        same(h,1 if middle[0][0]<middle[1][0] else -1)
        require(abs(h)==1 and (z["cost"][i,7]==2)==bool(pol),"eligibility")
        all_rows.append(dict(j=j,i=i,category=category,requested=bool(pol)))
        if not pol:
            continue
        route = routes["L"][i]
        same(route["xy"],xy)
        require(route["order"]==h and route["kind"]=="original","screen identity")
        same(votes["X"][i],votes["no_depth"][i])
        original = int(stable(*old))*h*pol
        require((i in accepted)==bool(original),"old vote")
        same(z["votes"][i],[original]*3 if original else votes["X"][i])
        rows.append(dict(j=j,i=i,category=category,people=meta["people"],xy=xy,
                         old=old,h=h,pol=pol,joints=[joints[k] for k in (5,6,11,12)],
                         accepted=bool(original)))
        requests.append(im)
    take = np.array([r["i"] for r in rows])
    counts = Counter(r["category"] for r in rows)
    require(counts==dict(person=15,board=24,step=28) and len(set(take))==67 and
            len(all_rows)==91 and accepted.issubset(set(take)),"panel")
    same(sorted(take),np.flatnonzero(z["cost"][:,7]==2))
    data = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    data.update({k:z[k][take] for k in ("ids","sha","group","part","fold","votes")})
    data.update(size=np.array([r["size"] for r in requests]),direct=d[take],fallback=votes["X"][take])
    same(data["sha"],[r["sha"] for r in requests])
    out.mkdir()
    dump(out/"requests.json",requests)
    dump(out/"scope.json",all_rows)
    np.savez(out/"panel.npz",**data)
    dump(out/"seal.json",dict(plan=PIN,code=digest(Path(__file__)),sources=[TRAIN,MIRROR,CAP],
                              files={p.name:digest(p) for p in out.iterdir()}))
    print("eligible",len(take),"groups",len(set(data["group"])),"accepted",len(accepted),
          "all categories",Counter(r["category"] for r in all_rows))
    print("requests",digest(out/"requests.json"),"panel",digest(out/"seal.json"))


def panel(folder,pin):
    meta=seal(folder,pin)
    require(meta["plan"]==digest(PROTOCOL)==PIN and meta["code"]==digest(Path(__file__))
            and meta["sources"]==[TRAIN,MIRROR,CAP],"roster version")
    return array(folder/"panel.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    freeze(**vars(p.parse_args()))
