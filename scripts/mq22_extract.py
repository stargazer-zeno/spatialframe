"""Extract private VISOR training contact geometry with the frozen MQ12 rules.

Usage: python -B scripts/mq22_extract.py TREE.json ROOT NEW_DIR [--reuse MQ8].
Contains annotation IDs and privileged locations. Do not publish output rows.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import PIL

from mq8_contacts import FILES, box
from mq8_data import digest, dump
from mq8_visor import center
from mq12_visor import assess, levels, select
from mq22_source import PIN, REV, check, entries, require

OLD = set(FILES["train"])
CODE = ("mq8_contacts","mq8_data","mq8_visor","mq10_diagnostics","mq10_evidence",
        "mq12_visor","mq22_source","mq22_extract")


def hashes():
    return {m:digest(Path(__file__).with_name(m+".py")) for m in CODE}


def one(frame):
    try:
        status,hands,targets,reject = select(frame)
    except ValueError as exc:
        if str(exc) not in ("unexpected VISOR coordinates","hand name and class disagree"):
            raise
        return dict(status=str(exc))
    record = dict(status=status,rejected=dict(reject))
    if not targets:
        return record
    h = [box(v) for v in hands]
    delta = center(h[1])[0]-center(h[0])[0]
    ordinal = int(delta<0) if delta!=0 else None
    separated = h[0][2]<h[1][0] or h[1][2]<h[0][0]
    crops = assess(hands,targets)
    require(not crops or len(crops)==len(targets),"partial windows")
    # Order hands by x and targets by name. Side labels are held separately.
    record.update(hands=sorted(center(b) for b in h),order=ordinal,separated=separated,targets=[])
    for i,(side,obj) in enumerate(targets):
        name = obj["name"].strip().casefold()
        if crops:
            require(crops[i]["name"]==name,"crop alignment")
        record["targets"].append(dict(side=side,name=name,point=center(box(obj)),
                                      levels=["formable"]+levels(crops[i]) if crops else []))
    record["targets"].sort(key=lambda x:x["name"])
    return record


def rows(path,meta):
    data = path.read_bytes()
    check(data,meta)
    doc = json.loads(data)
    require(doc["info"]["Dataset Name"]=="VISOR","unexpected source")
    for frame in doc["video_annotations"]:
        info = frame["image"]
        name = info["name"]
        require(info["video"]==path.stem and info["image_path"]==path.stem+"/"+name and
                Path(name).name==name and info["subsequence"],"invalid frame key")
        yield dict(video=path.stem,person=path.stem.split("_")[0],clip=info["subsequence"],
                   image=name,**one(frame))


def run(tree,root,out,reuse,old_only=False):
    files = entries(tree,root,reuse)
    out.mkdir()
    seen = set()
    summary = Counter()
    path = out/"rows.jsonl"
    with path.open("x") as f:
        for name,(p,meta) in files.items():
            if old_only and p.stem not in OLD:
                continue
            for row in rows(p,meta):
                key = (row["video"],row["image"])
                require(key not in seen,"duplicate frame")
                seen.add(key)
                summary[name] += 1
                print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)
            print(name,summary[name],len(seen),flush=True)
    require(len(summary)==(5 if old_only else len(files)) and min(summary.values())>0,"coverage")
    seal = dict(revision=REV,manifest=PIN,code=hashes(),python=sys.version.split()[0],
                pillow=PIL.__version__,numpy=np.__version__,counts=dict(summary),
                files={"rows.jsonl":digest(path)},old_only=old_only)
    dump(out/"seal.json",seal)
    print(len(seen),sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("tree","root","out"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--reuse",type=Path)
    cli.add_argument("--old-only",action="store_true",help="validate the original five training videos")
    args = cli.parse_args()
    run(args.tree,args.root,args.out,args.reuse,args.old_only)
