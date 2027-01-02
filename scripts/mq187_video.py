"""Read training video pairs once, cache verified compressed ranges under PARTS.

python -B scripts/mq187_video.py RAW PARTS PREVIOUS_VIDEO NEW_JSON
A single owner writes distinct blocks. Offline passes verify all consumed blocks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from mq186_video import (names, split, require, digest, dump, VIEWS, read_block, BLOCK,
                         PIN as FIRST, LENGTH)

PLAN = Path(__file__).resolve().parents[1]/"reports/mq187_clips/protocol.md"
PIN = "a880b4f31879715525da35da467774ed41ab4ae51a3820925ae51600e7425c0d"
ORDER = tuple(range(1,9))
LIMIT = 384


class Prefix:
    """Bound speculative reads to two blocks. No unbounded spool or path extraction."""
    def __init__(self,folder,pool=None):
        self.folder,self.pool = folder,pool
        self.b,self.pos = b"",0
        self.rows,self.pending = [],{}

    def read(self,n):
        require(0<n<=BLOCK,"bounded read")
        if self.pos==len(self.b):
            i = len(self.rows)
            require(i<LIMIT,"prefix budget")
            if self.pool is None:
                self.b,row = read_block(self.folder,i*BLOCK,False)
            else:
                for j in range(i,min(i+3,LIMIT)):
                    if j not in self.pending:
                        self.pending[j] = self.pool.submit(read_block,self.folder,j*BLOCK,True)
                self.b,row = self.pending.pop(i).result()
            self.rows.append(row)
            self.pos = 0
        k = self.pos
        self.pos = min(k+n,len(self.b))
        return self.b[k:self.pos]


def pairs(reader,clips):
    index = {name:(i,v) for i in ORDER for v,name in enumerate(names(clips[i]))}
    require(len(index)==2*len(ORDER),"member aliases")
    seen,cache = set(),{}
    at = 0
    with tarfile.open(fileobj=reader,mode="r|gz") as t:
        for item in t:
            if item.name not in index:
                continue
            key = index[item.name]
            require(key not in seen and item.isfile() and 0<item.size<=2**28,"member")
            b = t.extractfile(item).read()
            require(len(b)==item.size and b[:4]==bytes.fromhex("1a45dfa3"),"Matroska")
            cache[key] = b
            seen.add(key)
            while at<len(ORDER) and all((ORDER[at],j) in cache for j in (0,1)):
                i = ORDER[at]
                yield i,[cache.pop((i,j)) for j in (0,1)]
                at += 1
            if at==len(ORDER):
                break
    require(at==len(ORDER),"missing member")


def walk(raw,folder,reader,meta=None):
    require(digest(PLAN)==PIN and not folder.is_symlink(),"protocol or folder")
    people,clips = split(raw)
    require(all(clips[i][0]==people[0] for i in ORDER),"held subject")
    for i,data in pairs(reader,clips):
        record = [dict(name=name,size=len(b),sha256=sha256(b).hexdigest())
                  for name,b in zip(names(clips[i]),data,strict=True)]
        if meta is not None:
            require(record==meta["members"][str(i)],"video digest")
        yield i,data,record
    if meta is not None:
        require(meta["plan"]==PIN and meta["code"]==digest(Path(__file__)) and
                meta["blocks"]==reader.rows,"offline prefix")


def fetch(raw,folder,previous,out):
    require(not out.exists() and folder.is_dir() and not folder.is_symlink(),"output or parts")
    old = json.loads(previous.read_bytes())
    require(old["plan"]==FIRST and len(old["blocks"])==6,"base protocol")
    for i,row in enumerate(old["blocks"]):
        require(read_block(folder,i*BLOCK,False)[1]==row,"immutable prefix")
    members = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        reader = Prefix(folder,pool)
        for i,_,rec in walk(raw,folder,reader):
            members[str(i)] = rec
            print("pair",i,"blocks",len(reader.rows),flush=True)
        spare = [future.result()[1] for future in reader.pending.values()]
    require(reader.rows[:6]==old["blocks"],"prefix changed")
    manifest = dict(plan=PIN,code=digest(Path(__file__)),previous=digest(previous),
        blocks=reader.rows,extra=spare,bytes=len(reader.rows)*BLOCK,complete_archive=False,
        members=members)
    dump(out,manifest)
    print("bytes",manifest["bytes"],"extra",len(spare),"video",digest(out))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","folder","previous","out"):
        p.add_argument(k,type=Path)
    fetch(**vars(p.parse_args()))
