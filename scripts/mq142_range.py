"""Read only the central directory and small training manifest of OmniSpatial.

python -B scripts/mq142_range.py NEW
Public immutable revision, no credentials, no extraction to disk. Save derived
member metadata and byte-range digests only. All output folders are exclusive.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import zipfile

from mq8_data import dump
from mq77_policy import require

REV="6691f3288bb1ff207d6ead4d841b505de08a6fd8"
SIZE=6835246583
OID="6f3878c1cd839e4395dcd70c313228782e67a5d018488071890622aa88f1e198"
URL=f"https://huggingface.co/datasets/qizekun/OmniSpatial/resolve/{REV}/OmniSpatial-train.zip"
MB=1024*1024


def fetch(start,stop):
    require(0<=start<stop<=SIZE and stop-start<=4*MB,"range limit")
    cmd=["curl","--disable","--silent","--fail","--location","--max-redirs","4",
         "--proto","=https","--proto-redir","=https","--max-time","42","--max-filesize",str(max(8192,stop-start)),
         "--range",f"{start}-{stop-1}","--write-out","%{http_code}","--",URL]
    # Never log redirection targets or the signed transport URL.
    resp=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=52)
    require(resp.returncode==0 and resp.stdout[-3:]==b"206" and len(resp.stdout)==stop-start+3,
            f"range {start}..{stop-1}, curl status {resp.returncode}, http {resp.stdout[-3:]!r}, bytes {len(resp.stdout)-3}")
    return resp.stdout[:-3]


class Window(io.RawIOBase):
    def __init__(self,read_range=fetch):
        self.read_range=read_range
        self.offset=0
        self.total=0
        self.spans=[]

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        pos=(0,self.offset,SIZE)[whence]+offset
        if not 0<=pos<=SIZE:
            raise OSError("out of range")
        self.offset=pos
        return pos

    def read(self,n=-1):
        start=self.offset
        end=SIZE if n is None or n<0 else min(SIZE,start+n)
        if end==start:
            return b""
        require(end-start<=4*MB and self.total+end-start<=8*MB,"metadata limit")
        data=self.read_range(start,end)
        require(len(data)==end-start,"truncated range")
        self.spans.append(dict(start=start,end=end,sha256=sha256(data).hexdigest()))
        self.total+=len(data)
        self.offset=end
        return data


def manifest(archive):
    rows=[r for r in archive.infolist() if not r.is_dir()]
    require(len(set(r.filename for r in rows))==len(rows),"duplicate member")
    require(all(not k.filename.startswith("/") and ".." not in Path(k.filename).parts for k in rows),
            "malformed name")
    return {x.filename:dict(crc=x.CRC,size=x.file_size,compressed=x.compress_size,offset=x.header_offset)
            for x in rows}


def main(out):
    src=Window()
    with zipfile.ZipFile(src) as archive:
        members=manifest(archive)
    types=Counter(Path(n).suffix.lower() for n in members)
    print(len(members),types,src.total)
    print({k:v for k,v in members.items() if k.lower().endswith(".json") and "__MACOSX" not in k})
    out.mkdir()
    dump(out/"members.json",members)
    dump(out/"directory.json",dict(revision=REV,oid=OID,size=SIZE,files=len(members),types=types,
                                  total=src.total,spans=src.spans))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(**vars(parser.parse_args()))
