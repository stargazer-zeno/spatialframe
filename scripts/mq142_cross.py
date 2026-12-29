"""Run a label-free image-source audit for MQ142, including removed legacy rows.

python -B scripts/mq142_cross.py ASSETS MQ139 MQ57 MQ60 MQ87 INVENTORY NEW
Report JPEG or PNG byte screens separately from pixel and perceptual checks.
Private candidate pairs are retained for exclusion. Never join QA answers.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
from pathlib import Path
import struct
import zlib
import numpy as np
from PIL import Image,ImageOps

from mq8_data import digest,dump,read
from mq74_photos import dhash
from mq77_inputs import load
from mq77_policy import require
import mq139_inventory as inv
from mq142_manifest import PIN

IMAGE_INDEX="1f6b10ac3c93a9f2fb4592b4669b2e575baf61aac32bac5fb458c0457809bfae"
IMAGES="334515a022d69df96a9c8f1ec363875b8f3c53e8ba82ebe77c00b6b04f070709"
GROUPS="a94ae7100e88c9eb7ce69d7de69235aadbf6cd5f585996db4c6ab1eb6f7cc455"
VIEWS=["e964b92681f0030874b3aea1a8c1e20ba5d360cc51fbcbcdcdf563eb5d9320bd",
       "7155aaab5773655f8f8686cdd4d7f48ba3ee76e721585dcd5291ea3d0e814bd8",
       "292c9a3be93906a3331c2b0e0eeaa86f2b1412417821d39752200518ea01f9ed"]


def paths(assets,prior,first,second,third):
    index=load(assets/"raw/MirrorQA/image_index.json",IMAGE_INDEX)
    records=inv.legacy()
    require(index.keys()==records.keys(),"official image list")
    groups=load(prior/"group/groups.json",GROUPS)
    owners={r["uid"]:s for s,rows in groups.items() for r in rows}
    require(len(owners)==3910,"current population")
    current,legacy,locations=defaultdict(list),defaultdict(list),{}
    for name,r in records.items():
        sha=r["sha256"]
        path=assets/index[name]
        require(path.stem==sha,"image index")
        locations[sha]=path
        orig=r["legacy_split"]
        legacy[sha].append(orig)
        split="dev" if orig=="val" else orig
        uid=inv.opaque(f"MirrorQA|{split}|"+inv.opaque(name)[:20])
        if uid in owners:
            require(owners[uid]==split,"native identity")
            current[sha].append(split)
    image_file=prior/"data/images.jsonl"
    require(digest(image_file)==IMAGES,"prior fingerprints")
    previous={x["sha"]:x for x in read(image_file)}
    require(set(previous)==set(current) and sum(map(len,current.values()))==3910,"native images")
    panels={}
    for path,pin,name in zip([first/"blind",second/"blind",third/"panel"],VIEWS,
                             ("MQ57","MQ60","MQ87"),strict=True):
        for r in load(path/"views.json",pin):
            key=r["sha"]
            require(key not in panels,"reused HICO photo")
            panels[key]=name
            locations.setdefault(key,Path(r["image"]))
            if locations[key]!=Path(r["image"]):
                inv.pinned(Path(r["image"]),key)
    require(len(panels)==422 and len(legacy)==5518,"coverage")
    return current,legacy,locations,previous,panels


def identify(path,key,previous):
    blob=inv.pinned(path,key)
    if key in previous:
        record=previous[key]
    else:
        with Image.open(io.BytesIO(blob)) as im:
            rgb=im.convert("RGB")
            record=dict(sha=key,size=list(rgb.size),bits=dhash(rgb),basic=inv.basic(rgb),
                        mirror=inv.basic(ImageOps.mirror(rgb)),
                        pixel=sha256(struct.pack(">II",*rgb.size)+rgb.tobytes()).hexdigest())
    return dict(record,crc=zlib.crc32(blob),length=len(blob))


def distances(a,b):
    return ((a["bits"]^b["bits"]).bit_count(),(a["basic"]^b["basic"]).bit_count(),
        min((a["mirror"]^b["basic"]).bit_count(),(a["basic"]^b["mirror"]).bit_count()))


def check_pair(a,b):
    x,y,z=distances(a,b)
    return a["sha"]==b["sha"] or a["pixel"]==b["pixel"] or x<=5 or min(y,z)<=4


def similarity(left,right):
    def thumb(path):
        with Image.open(path) as im:
            return im.convert("RGB").resize((128,128),Image.Resampling.LANCZOS)
    a,b=thumb(left),thumb(right)
    u=np.asarray(a,float).ravel()
    result={}
    for name,img in (("plain",b),("mirror",ImageOps.mirror(b))):
        v=np.asarray(img,float).ravel()
        corr=float(np.corrcoef(u,v)[0,1]) if min(u.std(),v.std()) else None
        result[name]=dict(mae=float(abs(u-v).mean()),correlation=corr)
    return result


def counters(pairs,groups):
    values=[r for r in pairs if r["mirrorqa"] in groups]
    return dict(files=len(groups),rows=sum(map(len,groups.values())),candidates=len(values),
                exact=sum(r["hico"]==r["mirrorqa"] for r in values),pixel=sum(r["same_pixel"] for r in values),
                splits=Counter(s for r in values for s in groups[r["mirrorqa"]]),
                panels=Counter(r["panel"] for r in values))


def screen(images,reference):
    return dict(files=len(images),possible=sum((x["length"],x["crc"]) in reference for x in images))


def main(assets,prior,first,second,third,inventory,out):
    current,legacy,locations,previous,panels=paths(assets,prior,first,second,third)
    archive=load(inventory/"members.json",PIN)
    raw=[x for k,x in archive.items() if k.startswith("OmniSpatial-train/") and k.endswith(".png")]
    require(len(raw)==5127,"image inventory")
    keys={(k["size"],k["crc"]) for k in raw}
    with ThreadPoolExecutor(max_workers=2) as pool:
        all_files=dict(zip(locations,pool.map(lambda k:identify(locations[k],k,previous),locations),strict=True))
    print("fingerprints verified",len(all_files),flush=True)
    pairs=[]
    for h,source in panels.items():
        a=all_files[h]
        for j in legacy:
            b=all_files[j]
            if check_pair(a,b):
                pairs.append(dict(hico=h,mirrorqa=j,panel=source,legacy=legacy[j],current=current.get(j,[]),
                             same_pixel=a["pixel"]==b["pixel"],distances=distances(a,b),
                             similarity=similarity(locations[h],locations[j])))
    report=dict(panel_sizes=Counter(panels.values()),legacy=counters(pairs,legacy),current=counters(pairs,current),
                candidate_details=[{k:r[k] for k in ("panel","current","legacy","distances","similarity")}
                                   for r in pairs],
                omni=dict(png=len(raw),distinct_keys=len(keys),mirrorqa=screen([all_files[k] for k in legacy],keys),
                          hico=screen([all_files[k] for k in panels],keys)))
    out.mkdir()
    dump(out/"pairs.json",pairs)
    dump(out/"fingerprints.json",all_files)
    dump(out/"cross.json",report)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),views=VIEWS,omni=PIN,images=IMAGES,groups=GROUPS,
                             files={p.name:digest(p) for p in out.iterdir()}))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs=7)
    main(*p.parse_args().paths)
