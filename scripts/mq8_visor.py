"""Prepare anonymous per-frame VISOR contact inputs only. Usage: python scripts/mq8_visor.py VISOR_RUN.

Requires the pinned VISOR probe frames.jsonl. Hand boxes are training-independent
annotations; their centers are exposed, but handedness and contact labels are not.
"""
import argparse
import json
from pathlib import Path
from mq8_data import dump, read, digest


def center(box):
    x,y,a,b=box
    assert a>x and b>y
    return [(x+a)/2,(y+b)/2]


def prepare(run):
    src=run/"frames.jsonl"
    rows=read(src)
    assert len({r['sha256'] for r in rows})==len(rows)
    assert len({r['id'] for r in rows})==len(rows)
    with (run/"public.jsonl").open("x") as fp, (run/"regions.jsonl").open("x") as fr:
        for r in rows:
            assert digest(Path(r["image"]))==r["sha256"]
            hands=sorted([center(r["left_box"]),center(r["right_box"])])
            assert hands[0][0]!=hands[1][0]
            print(json.dumps(dict(id=r["id"],sha=r["sha256"],image=r["image"],object=r["object_name"])),file=fp)
            print(json.dumps(dict(id=r["id"],points=hands)),file=fr)
    for file,seal in [('public.jsonl','inputs.seal.json'),('regions.jsonl','pose.seal.json')]:
        dump(run/seal,dict(n=len(rows),source=digest(src),code=digest(Path(__file__)),files={file:digest(run/file)}))
    print("Anonymous VISOR contact evaluation",len(rows),digest(src))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    prepare(p.parse_args().root)
