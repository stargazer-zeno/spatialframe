"""Stream verified video blocks once. Save synchronized raw RGB samples in a private cache.

python -B scripts/mq188_media.py RAW PARTS RUN PANEL_PIN CACHE [--watch PID_FILE]
A closed per-clip index is the only ready marker. Reruns validate existing receipts.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile
import time

import numpy as np
from mq186_video import names
from mq187_data import decode, synced, chart
from mq188_data import (ALL, PILOT, SIZE, indices, read_panel, prior, split, require, digest,
                        versions, sources)
from mq188_fetch import (BLOCK, COUNT, OFFICIAL, TOTAL, verified, publish, write, part)


def code():
    return versions()+sources("188_media")


def json_at(p):
    return json.loads(p.read_bytes())


def index(folder,i):
    return folder/f"{i:03d}.json"


def resume(folder,i,key,n,deep=False):
    path = index(folder,i)
    if not path.exists():
        return None
    require(not path.is_symlink(),"linked receipt")
    r = json_at(path)
    require(r["key"]==key and r["clip"]==i and r["images"]==n,"incompatible receipt")
    d = folder/r["attempt"]
    require(d.parent==folder and not d.is_symlink() and d.name.startswith(f"{i:03d}.a")
            and d.name.split(".a")[1].isdigit(),"attempt")
    require(len(r["files"])>0 and all(Path(k).name==k and not (d/k).is_symlink()
            and (d/k).stat().st_size==row[0] and (not deep or digest(d/k)==row[1])
            for k,row in r["files"].items()),"file integrity")
    return d,r


def attempt(folder,i):
    folder.mkdir(exist_ok=True)
    require(not folder.is_symlink() and not index(folder,i).exists(),"existing receipt")
    for j in range(1,100000):
        d = folder/f"{i:03d}.a{j}"
        if not d.exists():
            d.mkdir()
            return d
    raise ValueError("attempt count")


def finish(d,i,n,key,**extra):
    files = {p.name:[p.stat().st_size,digest(p)] for p in sorted(d.iterdir())}
    require(files,"empty")
    write(index(d.parent,i),dict(clip=i,images=n,attempt=d.name,key=key,files=files,**extra))


class Blocks:
    def __init__(self,folder,watch):
        self.folder,self.watch = folder,watch
        self.data,self.pos,self.rows = b"",0,[]

    def read(self,n):
        require(0<n<=BLOCK,"read length")
        if self.pos==len(self.data):
            i = len(self.rows)
            if i==COUNT:
                return b""
            _,m = part(self.folder,i)
            while not m.exists():
                require(self.watch is not None,f"missing block {i}")
                pid = int(self.watch.read_text())
                cmd = Path(f"/proc/{pid}/cmdline")
                if not cmd.exists() or b"mq188_fetch.py" not in cmd.read_bytes():
                    require(m.exists(),f"download not active at block {i}")
                    break
                time.sleep(5)
            self.data,row = verified(self.folder,i)
            self.rows.append(row)
            self.pos = 0
        a = self.pos
        self.pos = min(a+n,len(self.data))
        return self.data[a:self.pos]


def paired(stream,clips):
    want = {name:(i,k) for i,c in enumerate(clips) for k,name in enumerate(names(c))}
    require(len(want)==2*len(clips),"training names")
    saved,seen = {},set()
    with tarfile.open(fileobj=stream,mode="r|gz") as f:
        for item in f:
            if item.name not in want:
                continue
            i,k = want[item.name]
            require((i,k) not in seen and item.isfile() and 0<item.size<=2**29,"member")
            b = f.extractfile(item).read()
            require(len(b)==item.size and b.startswith(bytes.fromhex("1a45dfa3")),"Matroska")
            seen.add((i,k))
            saved[i,k] = b
            if (i,1-k) in seen:
                yield i,[saved.pop((i,v)) for v in (0,1)]
    require(len(seen)==len(want) and not saved,"incomplete training members")


def identity(pin):
    import av
    return dict(panel=pin,code=code(),av=av.__version__)


def locate(cache,i,pin,n,deep=False):
    val = resume(cache,i,identity(pin),n,deep)
    require(val is not None,"unready clip "+str(i))
    d,r = val
    required = {"frames.json"}|({f"{j}.rgb" for j in range(n)} if i>=9 else set())
    require(required.issubset(r["files"]) and len(r["members"])==2,"media files")
    return d,r


def rgb(d,r,j):
    name = f"{j}.rgb"
    b = (d/name).read_bytes()
    require(sha256(b).hexdigest()==r["files"][name][1],"RGB integrity")
    return np.frombuffer(b,np.uint8).reshape(SIZE[1],SIZE[0],3)


def prepare(raw,parts,run,pin,cache,watch=None):
    key = identity(pin)
    data = read_panel(run/"panel",pin)
    cache.mkdir(exist_ok=True)
    _,clips = split(raw)
    prev = [prior(run.parent,k) for k in (0,1)]
    meta = [json_at(d/"video.json")["members"] for d in prev]
    frames = [json_at(d/"panel/frames.json") for d in prev]
    stream = Blocks(parts,watch)
    for i,buf in paired(stream,clips):
        members = [dict(name=name,size=len(b),sha256=sha256(b).hexdigest())
                   for name,b in zip(names(clips[i]),buf,strict=True)]
        n,rows = indices(data,i)
        count = int(rows.sum())
        if index(cache,i).exists():
            d,r = locate(cache,i,pin,count,True)
            require(members==r["members"],"source changed")
            print("reused",i,count,flush=True)
            continue
        d = attempt(cache,i)
        sample = list(range(0,n,50))
        if i<9:
            require(members==(meta[1][str(i)] if i else meta[0]),"prior MKV")
            hashes = frames[1][str(i)]["hashes"] if i else frames[0]
            info = dict(legacy=True,hashes=hashes,sample=sample)
        else:
            views,stats = zip(*(decode(b,n,sample) for b in buf),strict=True)
            synced(stats)
            imgs = [x for p in zip(*views,strict=True) for x in p]
            hashes = []
            for j,a in enumerate(imgs):
                content = a.tobytes()
                hashes.append(sha256(content).hexdigest())
                publish(d/f"{j}.rgb",content)
            if i in PILOT:
                chart(imgs,data["uv"][rows],d/"alignment.png")
            info = dict(legacy=False,hashes=hashes,sample=sample,stats=stats)
            del imgs,views
        require(len(hashes)==count,"sample count")
        write(d/"frames.json",info)
        for j,h in enumerate(hashes):
            if i>=9:
                require(digest(d/f"{j}.rgb")==h,"pixel write")
        finish(d,i,count,key,members=members)
        print("ready",i,"images",count,"blocks",len(stream.rows),"time",int(time.time()),flush=True)
    while len(stream.rows)<COUNT:
        stream.read(BLOCK)
    archive = run/"archive.json"
    while not archive.exists():
        require(watch is not None,"full digest unavailable")
        pid = int(watch.read_text())
        cmd = Path(f"/proc/{pid}/cmdline")
        if not cmd.exists() or b"mq188_fetch.py" not in cmd.read_bytes():
            require(archive.exists(),"missing complete digest")
            break
        time.sleep(5)
    z = json_at(archive)
    require(z["blocks"]==stream.rows and z["total"]==TOTAL and z["official_md5"]==OFFICIAL,
            "full archive mismatch")
    final = dict(archive=digest(archive),key=key,clips=[digest(index(cache,i)) for i in ALL])
    if (cache/"ready.json").exists():
        require(json_at(cache/"ready.json")==final,"global receipt")
    else:
        write(cache/"ready.json",final)
    print("complete",digest(cache/"ready.json"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","run","pin","cache"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--watch",type=Path)
    prepare(**vars(p.parse_args()))
