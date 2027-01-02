"""Select 130 disjoint moments for the MQ205 paired test.

python -B scripts/mq205_sample.py STREAM CACHE MQ190_CAPTURE MQ198_PANEL OUT
Read only timing fields from the authenticated roster. Save identifiers and hashes.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq188_data import sources,same,require,digest,receipt,write,indices,PILOT,versions
from mq188_media import json_at
from mq189_capture import PANEL,seal
from mq198_sample import (middle,record,code as previous,ARCHIVE,OLD,CLIPS as OLD_CLIPS)
from mq198_capture import records as earlier,SAMPLE

PLAN = Path(__file__).resolve().parents[1]/"reports/mq205_cross/protocol.md"
PIN = "705e5677d358cd4978e8c48bf2d4db7cb300836925eaaffa446ec98361caf18c"
OFFSETS = (10,11,12,13,15,16,17,18,20,21)
CLIPS = tuple(30*h+i for h in range(13) for i in OFFSETS)


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,SAMPLE]+sources("198_capture","205_sample")


def timing(data,i):
    n,mask = indices(data,i)
    j = middle(n)
    ix = int(np.flatnonzero(mask[::2])[j])
    same([50*j,i//30,i],[data[k][ix] for k in ("frame","subject","clip")])
    return j,ix,int(mask.sum())


def check(keys,old):
    require(len(keys)==len(set(keys))==260 and not set(keys).intersection(old),"image overlap")


def prepare(stream,cache,prior,past,out):
    version = code()
    require(digest(stream/"archive.json")==ARCHIVE and digest(prior/"seal.json")==OLD,"inputs")
    other = [h for q in earlier(past) for h in q["hashes"]]
    before = json_at(prior/"seal.json")["hashes"]
    require(len(before)==136 and len(other)==130,"old coverage")
    receipt(stream/"panel",PANEL,versions())
    with np.load(stream/"panel/points.npz",allow_pickle=False) as z:
        data = {k:z[k] for k in ("clip","frame","subject","counts")}
    require(len(set(CLIPS))==130 and not set(CLIPS).intersection((*PILOT,*OLD_CLIPS)),"clips")
    rows = []
    for i in CLIPS:
        j,ix,count = timing(data,i)
        row = record(cache,i,j,count)
        same(row["frame"],50*j)
        rows.append(dict(row,time=ix,subject=i//30))
    keys = [h for r in rows for h in r["hashes"]]
    check(keys,set(other).union(before))
    out.mkdir()
    write(out/"sample.json",rows)
    stats = dict(subjects=13,times=len(rows),images=len(keys),clips=len(CLIPS),offsets=OFFSETS,
                 prior_images=len(other)+len(before),previous_overlap=0,unique=len(set(keys)))
    write(out/"support.json",stats)
    print(stats)
    seal(out,version,parent=ARCHIVE)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("stream","cache","prior","past","out"):
        p.add_argument(k,type=Path)
    prepare(**vars(p.parse_args()))
