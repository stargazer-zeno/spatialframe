"""Read the first training pair from a bounded, resumable ASPset-510 stream.

python -B scripts/mq186_video.py RAW PARTS NEW_JSON
Keep checked compressed blocks in PARTS. Never extract tar paths to disk.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
from mq81_data import BASE, split, require, dump, digest

PLAN = Path(__file__).resolve().parents[1]/"reports/mq186_video/protocol.md"
PIN = "7b53b976793c0cbde131fad0e2fcd483ca4af8fe9200e9c91c3f5ac2f656209e"
URL = "https://archive.org/download/aspset510/aspset510_v1_trainval-videos.tar.gz"
LENGTH = 23719067106
BLOCK = 8*2**20
VIEWS = ("left","right")


def request(start,end):
    args = ["curl","-fsSL","--proto","=https","--max-redirs","4","--max-time","90",
            "--connect-timeout","15","--retry","2","--retry-delay","2",
            "--max-filesize",str(end-start+1),"--range",f"{start}-{end}",
            "--dump-header","/dev/stderr",URL]
    r = subprocess.run(args,capture_output=True)
    headers = r.stderr.decode(errors="replace").lower().splitlines()
    ranges = [s for s in headers if s.startswith("content-range:")]
    codes = [s.split()[1] for s in headers if s.startswith("http/")]
    print("range",start,end,codes,ranges[-1:],len(r.stdout),"exit",r.returncode,flush=True)
    require(r.returncode==0 and codes and codes[-1]=="206" and ranges and
            ranges[-1]==f"content-range: bytes {start}-{end}/{LENGTH}" and
            len(r.stdout)==end-start+1,"incomplete range")
    return r.stdout


def read_block(folder,start,fetch):
    end = min(start+BLOCK,LENGTH)-1
    path = folder/f"{start:012d}.part"
    meta = path.with_suffix(".json")
    require(not path.is_symlink() and not meta.is_symlink(),"regular path")
    if meta.exists():
        b = path.read_bytes()
    else:
        require(fetch and not path.exists(),"missing or unreceipted block")
        b = request(start,end)
    row = dict(url=URL,total=LENGTH,start=start,end=end,sha256=sha256(b).hexdigest())
    require(len(b)==end-start+1,"length")
    if meta.exists():
        require(json.loads(meta.read_bytes())==row,"block integrity")
    else:
        with path.open("xb") as f:
            f.write(b)
        require(digest(path)==row["sha256"],"write")
        dump(meta,row)
    return b,row


class Stream:
    """Sequential compressed bytes, including skipped middle-camera data."""
    def __init__(self,folder,fetch,blocks=16):
        self.folder,self.fetch,self.blocks = folder,fetch,blocks
        self.b = b""
        self.pos = 0
        self.rows = []

    def read(self,n):
        require(0<n<=BLOCK,"bounded read")
        if self.pos==len(self.b):
            offset = len(self.rows)*BLOCK
            if offset>=LENGTH:
                return b""
            require(len(self.rows)<self.blocks,"prefix budget")
            self.b,row = read_block(self.folder,offset,self.fetch)
            self.rows.append(row)
            self.pos = 0
        j = min(self.pos+n,len(self.b))
        data = self.b[self.pos:j]
        self.pos = j
        return data


def names(pair):
    s,c = pair
    require(s.isalnum() and c.isalnum(),"identifiers")
    return [BASE+f"videos/{s}/{s}-{c}-{v}.mkv" for v in VIEWS]


def select(stream,pair):
    files = {}
    wanted = names(pair)
    with tarfile.open(fileobj=stream,mode="r|gz") as t:
        for item in t:
            if item.name not in wanted:
                continue
            require(item.name not in files and item.isfile() and 0<item.size<=2**27,"member")
            b = t.extractfile(item).read()
            require(len(b)==item.size and b[:4]==bytes.fromhex("1a45dfa3"),"Matroska")
            files[item.name] = b
            if len(files)==len(wanted):
                break
    require(len(files)==len(wanted),"missing view")
    return [files[key] for key in wanted]


def get(raw,folder,fetch):
    require(digest(PLAN)==PIN,"protocol")
    people,clips = split(raw)
    pair = clips[0]
    require(pair[0]==people[0] and not folder.is_symlink(),"subject or directory")
    if fetch:
        folder.mkdir(mode=0o700,exist_ok=True)
    reader = Stream(folder,fetch)
    data = select(reader,pair)
    manifest = dict(plan=PIN,code=digest(Path(__file__)),blocks=reader.rows,
                    bytes=sum(x["end"]+1-x["start"] for x in reader.rows),
                    complete_archive=False,members=[dict(name=name,size=len(b),sha256=sha256(b).hexdigest())
                    for name,b in zip(names(pair),data,strict=True)])
    return data,manifest


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    require(not a.out.exists(),"new output")
    _,record = get(a.raw,a.folder,True)
    dump(a.out,record)
    print("prefix",record["bytes"],"member sizes",[d["size"] for d in record["members"]])
    print("video",digest(a.out))
