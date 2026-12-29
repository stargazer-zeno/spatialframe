"""Project the official OmniSpatial training manifest to input fields only.

python -B scripts/mq142_manifest.py INVENTORY NEW
Read one bounded member by its recorded offset and CRC. Preserve a private
projection for reproducibility. No images, test files or labels are exported.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import zlib

from mq8_data import dump,digest
from mq77_inputs import load
from mq77_policy import require
from mq142_range import fetch,REV,SIZE,OID,MB

NAME="OmniSpatial-train/data.json"
PIN="8aa9d3718120285b829fc6a8950eafe25d07ec8e7461c7d976b79caf1c75ed3c"
SAFE={"id","image","image_id","image_path","img_path","image_name","file_name","question",
      "options","task_type","sub_task_type","sub_sub_task_type","task","subtask"}


def extract(buf,name,entry):
    sig,_,flags,method,_,_,_,_,_,n,m=struct.unpack_from("<4s5H3I2H",buf)
    require(sig==b"PK\x03\x04" and not flags&1 and method==8 and
            buf[30:30+n]==name.encode(),"wrong ZIP member")
    start=30+n+m
    end=start+entry["compressed"]
    require(end<=len(buf) and 0<entry["size"]<4*MB,"member extent")
    dec=zlib.decompressobj(-15)
    raw=dec.decompress(buf[start:end],entry["size"]+1)
    require(dec.eof and not dec.unused_data and len(raw)==entry["size"] and
            zlib.crc32(raw)==entry["crc"],"manifest integrity")
    return raw


def project(raw):
    # Drop all non-input values at JSON construction, including nested answers.
    def keep(record):
        if "question" in record or "options" in record:
            return {k:v for k,v in record.items() if k in SAFE}
        return {k:v for k,v in record.items() if k in SAFE or isinstance(v,(dict,list))}
    return json.loads(raw,object_hook=keep)


def main(inventory,out):
    index=load(inventory/"members.json",PIN)
    entry=index[NAME]
    start=entry["offset"]
    end=min(r["offset"] for r in index.values() if r["offset"]>start)
    require(start==725 and end==141860,"unexpected record")
    buf=fetch(start,end)
    raw=extract(buf,NAME,entry)
    items=project(raw)
    require(isinstance(items,list) and items and all(isinstance(r,dict) and set(r)<=SAFE and
               {"id","question","options","task_type"}<=set(r) for r in items),"training schema")
    print(len(items),Counter(tuple(sorted(t)) for t in items).most_common(4))
    print(Counter((type(t["options"]).__name__,len(t["options"])) for t in items).most_common(6))
    out.mkdir()
    dump(out/"inputs.json",items)
    dump(out/"seal.json",dict(revision=REV,archive_oid=OID,archive_size=SIZE,start=start,end=end,
         range_sha=sha256(buf).hexdigest(),manifest_sha=sha256(raw).hexdigest(),members=PIN,
         code=digest(Path(__file__)),files={"inputs.json":digest(out/"inputs.json")}))
    print(digest(out/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("inventory","out"):
        p.add_argument(key,type=Path)
    main(**vars(p.parse_args()))
