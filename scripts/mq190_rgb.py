"""Replay only the first nine training clips and bind image bytes to historical seals.

python -B scripts/mq190_rgb.py RAW PARTS RUNS CACHE NEW_DIR
The output RGB cache contains no projected points, answers, or person names.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from mq186_data import frames as first
from mq187_data import frames as other
from mq188_data import prior, require, digest, array, write, sources
from mq188_media import locate, json_at, index, code as media_code
from mq189_capture import PANEL, SIZE

PLAN = Path(__file__).resolve().parents[1]/"reports/mq190_subject/protocol.md"
PIN = "83e53bc23e4004c3ffe8046f6f02b06ad69182ab13ce08c088e919cd89e56ce6"
COUNTS = (8,8,24,14,12,10,6,18,20)


def code():
    require(digest(PLAN)==PIN,"plan")
    return [PIN]+media_code()+sources("189_capture","190_rgb")


def order(cache):
    hashes,media = [],[]
    for i,n in enumerate(COUNTS):
        d,_ = locate(cache,i,PANEL,n,True)
        row = json_at(d/"frames.json")
        require(row["legacy"] and len(row["hashes"])==n and
                row["sample"]==list(range(0,n*25,50)),"source")
        hashes.extend(row["hashes"])
        media.append(digest(index(cache,i)))
    require(len(set(hashes))==len(hashes)==120,"image count")
    return hashes,media


def decoded(raw,parts,root):
    start,rest = [prior(root,k) for k in (0,1)]
    images,hashes,_ = first(raw,parts,start/"video.json")
    require(hashes==json_at(start/"panel/frames.json"),"first ledger")
    yield 0,images
    del images
    ledger = json_at(rest/"panel/frames.json")
    counts = array(rest/"panel/points.npz")["counts"].tolist()
    for i,images,report in other(raw,parts,rest/"video.json",counts):
        require(ledger[str(i)]==json_at_record(report),"clip ledger")
        yield i,images


def json_at_record(record):
    import json
    return json.loads(json.dumps(record,allow_nan=False))


def pixels(path,pin):
    b = path.read_bytes()
    require(sha256(b).hexdigest()==pin,"RGB")
    return np.frombuffer(b,np.uint8).reshape(SIZE[1],SIZE[0],3)


def prepare(raw,parts,root,cache,out):
    import av
    version = code()
    hashes,media = order(cache)
    out.mkdir()
    seen,pos = [],0
    for i,images in decoded(raw,parts,root):
        require(i==len(seen) and len(images)==COUNTS[i],"clip order")
        for a in images:
            require(a.shape==(SIZE[1],SIZE[0],3) and a.dtype==np.uint8,"RGB array")
            data = a.tobytes()
            require(sha256(data).hexdigest()==hashes[pos],"RGB identity")
            p = out/f"{pos:03d}.rgb"
            with p.open("xb") as f:
                f.write(data)
            pos += 1
        seen.append(i)
        print("aligned",i,"views",pos,flush=True)
    require(seen==list(range(9)) and pos==120,"incomplete prefix")
    dest = out/"seal.json"
    write(dest,dict(code=version,hashes=hashes,media=media,panel=PANEL,av=av.__version__))
    print("seal",digest(dest))


def reload(cache,folder,pin):
    import av
    path = folder/"seal.json"
    require(digest(path)==pin,"RGB seal")
    hashes,media = order(cache)
    require(json_at(path)==dict(code=code(),hashes=hashes,media=media,panel=PANEL,av=av.__version__),
            "media compatibility")
    return hashes


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","root","cache","out"):
        cli.add_argument(k,type=Path)
    prepare(**vars(cli.parse_args()))
