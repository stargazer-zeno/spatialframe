"""Select MQ198 images using clip order and timing only.

python -B scripts/mq198_sample.py STREAM CACHE PRIOR_CAPTURE NEW_DIR
Bind 65 time points to media receipts. Do not export locations or answers.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq188_data import sources, same, require, digest, write, read_panel, indices, PILOT
from mq188_media import locate, json_at, index, code as media
from mq189_capture import PANEL, seal

PLAN = Path(__file__).resolve().parents[1]/"reports/mq198_people/protocol.md"
PIN = "3e9368bfc47d91933b009e4bdaf64b5f7f3fdc1fbbc30ebb64287c9cbc5b55fe"
ARCHIVE = "3ecf447a2979de7921f539d44416e457c9f53b57ce98444fbc2023aeea1989fb"
OLD = "48e8fbe2f778a0f29b31fab80dc8cc17e9efd3029b9a49cd87d0472afdbfb933"
CLIPS = tuple(30*h+i for h in range(13) for i in range(9,30,5))


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,ARCHIVE,PANEL,OLD]+media()+sources("198_sample")


def middle(n):
    require(isinstance(n,int) and n>0,"frame count")
    return ((n+49)//50)//2


def record(cache,i,j,count):
    d,r = locate(cache,i,PANEL,count)
    m = json_at(d/"frames.json")
    require(digest(d/"frames.json")==r["files"]["frames.json"][1] and not m["legacy"],
            "media metadata")
    same(m["sample"],np.arange(count//2)*50)
    keys = [r["files"][str(q)+".rgb"][1] for q in range(count)]
    same(keys,m["hashes"])
    require(j==len(m["sample"])//2,"midpoint")
    return dict(clip=i,frame=50*j,first=2*j,views=count,receipt=digest(index(cache,i)),
                hashes=keys[2*j:2*j+2])


def prepare(stream,cache,prior,out):
    version = code()
    require(digest(stream/"archive.json")==ARCHIVE and digest(prior/"seal.json")==OLD,
            "input archives")
    data = read_panel(stream/"panel",PANEL)
    require(len(set(CLIPS))==65 and not set(CLIPS).intersection(PILOT),"new clips")
    rows = []
    for i in CLIPS:
        n,mask = indices(data,i)
        j = middle(n)
        ix = int(np.flatnonzero(mask[::2])[j])
        row = record(cache,i,j,int(mask.sum()))
        same([row["frame"],i//30,i],[data[k][ix] for k in ("frame","subject","clip")])
        rows.append(dict(row,time=ix,subject=i//30))
    keys = [key for q in rows for key in q["hashes"]]
    require(len(keys)==len(set(keys))==130 and not set(keys).intersection(
            json_at(prior/"seal.json")["hashes"]),"new unique images")
    out.mkdir()
    write(out/"sample.json",rows)
    stats = dict(subjects=13,times=len(rows),images=len(keys),clips=len(CLIPS),offsets=list(CLIPS[:5]),
                 previous_overlap=0,unique=len(set(keys)))
    write(out/"support.json",stats)
    print(stats)
    seal(out,version,parent=ARCHIVE)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("stream","cache","prior","out"):
        p.add_argument(k,type=Path)
    prepare(**vars(p.parse_args()))
