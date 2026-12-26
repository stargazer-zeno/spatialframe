"""Pin and check public VISOR training metadata for the MQ22 audit.

Usage: python -B scripts/mq22_source.py TREE.json ROOT [--reuse MQ8] [--fetch].
Download only missing training JSONs when explicitly requested. No images.
See reports/mq22_contact/protocol.md for provenance, attribution and usage.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

REV = "fab59542e7816b1be96699ebfdd405bc299064f1"
PREFIX = "2v6cgv1x04ol22qp9rm9x2j6a7/GroundTruth-SparseAnnotations/annotations/train"
ROOT = "https://huggingface.co/datasets/hk239/VISOR/resolve/"+REV+"/"
PIN = "06ce24f49a5c05fc4c7bc39a38c4b43026eb8651b2be4a47287750fc7c31438f"


def require(cond,why):
    if not cond:
        raise ValueError(why)


def manifest(path):
    table = {}
    for item in json.loads(path.read_bytes()):
        if not item["path"].endswith(".json"):
            continue
        name = item["path"].split("/")[-1]
        require(re.fullmatch(r"P[0-9]{2}_[0-9]{2,3}\.json",name)
                and item["type"]=="file" and item["path"]==PREFIX+"/"+name
                and name not in table,"invalid training file")
        table[name] = [item["size"],item.get("lfs",item)["oid"]]
    encoded = json.dumps(table,sort_keys=True,separators=(",",":")).encode()
    require(sha256(encoded).hexdigest()==PIN,"incomplete or different source")
    return dict(sorted(table.items()))


def check(data,expected):
    size,oid = expected
    require(len(data)==size,"byte count")
    h = sha256(data).hexdigest()
    actual = h if len(oid)==64 else sha1(b"blob %d\x00"%size+data).hexdigest()
    require(actual==oid,"revision mismatch")
    return h


def entries(tree,root,reuse):
    paths = {}
    for name,meta in manifest(tree).items():
        old = reuse/"annotations"/"train"/name if reuse else None
        path = old if old and old.exists() else root/name
        paths[name] = (path,meta)
    return paths


def obtain(name,path,expected,fetch):
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(name)
        req = Request(ROOT+PREFIX+"/"+name,headers={"User-Agent":"SpatialFrame-MQ22/1.0"})
        for attempt in range(4):
            try:
                with urlopen(req,timeout=50) as obj:
                    require(obj.status==200,"fetch status")
                    data = obj.read(expected[0]+1)
                check(data,expected)
                break
            except (OSError,ValueError) as e:
                print("retry",name,attempt+1,type(e).__name__,getattr(e,"code",None),flush=True)
                if attempt==3:
                    raise
                time.sleep(2**attempt)
        with path.open("xb") as dest:
            dest.write(data)
        path.chmod(0o400)
    h = check(path.read_bytes(),expected)
    print("verified",name,expected[0],h,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--fetch",action="store_true")
    args = parser.parse_args()
    records = entries(args.tree,args.root,args.reuse)
    if args.fetch:
        args.root.mkdir(exist_ok=True,mode=0o700)
    print("training JSON",len(records),"missing",sum(not p.exists() for p,_ in records.values()),flush=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(obtain,k,p,e,args.fetch) for k,(p,e) in records.items()]
        for job in jobs:
            job.result()
    print("verified entire training split",PIN)
