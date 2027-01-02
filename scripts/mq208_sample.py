"""Build MQ208's fixed 78-pair roster and measure overlap with three prior batches.

python -B scripts/mq208_sample.py STREAM CACHE MQ190_CAPTURE MQ198_PANEL MQ205_PANEL OUT
Use ordinal and pixel identifiers without reading coordinates or target values.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq188_data import sources,same,require,digest,receipt,write,PILOT,versions
from mq188_media import json_at
from mq189_capture import PANEL,seal
from mq198_sample import record,ARCHIVE,OLD,CLIPS as OLD_CLIPS
from mq198_capture import records as earlier
from mq205_sample import timing,CLIPS as RECENT
from mq205_capture import records as last,code as previous

PLAN = Path(__file__).resolve().parents[1]/"reports/mq208_holdout/protocol.md"
PIN = "9cdb967abc3f1abd0a524c66f2f6e6d78cd0c2d921877a893d50aaa607302a28"
OFFSETS = (22,23,25,26,27,28)
CLIPS = tuple(30*h+i for h in range(13) for i in OFFSETS)


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN]+sources("208_sample")


def coverage(keys,old):
    require(len(keys)==156 and len(old)==3,"panel size")
    return dict(unique=len(set(keys)),duplicates=len(keys)-len(set(keys)),
                prior_images=[len(b) for b in old],
                previous_overlap=[len(set(keys).intersection(b)) for b in old],
                clip_overlap=[len(set(CLIPS).intersection(b)) for b in (PILOT,OLD_CLIPS,RECENT)])


def prepare(stream,cache,prior,past,cross,out):
    version = code()
    require(digest(stream/"archive.json")==ARCHIVE and digest(prior/"seal.json")==OLD,"inputs")
    old = [json_at(prior/"seal.json")["hashes"],[h for q in earlier(past) for h in q["hashes"]],
           [h for q in last(cross) for h in q["hashes"]]]
    same([len(v) for v in old],[136,130,260])
    receipt(stream/"panel",PANEL,versions())
    with np.load(stream/"panel/points.npz",allow_pickle=False) as z:
        data = {k:z[k] for k in ("clip","frame","subject","counts")}
    require(len(set(CLIPS))==78,"clip count")
    rows = []
    for i in CLIPS:
        j,ix,count = timing(data,i)
        row = record(cache,i,j,count)
        same(row["frame"],50*j)
        rows.append(dict(row,time=ix,subject=i//30))
    keys = [h for r in rows for h in r["hashes"]]
    stats = dict(subjects=13,times=len(rows),images=len(keys),clips=len(CLIPS),offsets=OFFSETS,
                 **coverage(keys,old))
    out.mkdir()
    write(out/"sample.json",rows)
    write(out/"support.json",stats)
    print(stats)
    seal(out,version,parent=ARCHIVE)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("stream","cache","prior","past","cross","out"):
        p.add_argument(k,type=Path)
    prepare(**vars(p.parse_args()))
