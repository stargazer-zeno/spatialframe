"""Freeze an isolated, ordered list of distinct MQ196 training questions.

python -B scripts/mq196_panel.py RUNS NEW_DIR
Verify the pose and text identities. Keep model requests separate from row keys.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq30_data import plan
from mq79_prepare import parse
from mq150_data import run, array
from mq180_data import same, require, dump, digest
from mq181_data import PRIOR, TAGS
from mq77_inputs import seal as verify
from mq193_fit import seal, sources
from mq195_check import archive, PHOTO
from mq196_views import clean, prompts, code as protocol

TRAIN = "e3bbe01d2d0307c23f9c60ea9efbab15f64fdc48291a57727341d92a321593da"


def code():
    return protocol()+[TRAIN,PHOTO,*PRIOR]+sources("30_data","79_prepare","196_panel")


def prepare(root,out):
    version = code()
    base,photo = run(root,"16_body"),run(root,"181_transfer")
    require(digest(base/"plan/seal.json")==TRAIN,"training inventory")
    public,index,_,_ = plan(base)
    archive(photo)
    requests,keys,info = {},{},{}
    for q,tag in enumerate(TAGS):
        d = array(photo/"panel"/(tag+".npz"))
        src = run(root,tag)
        verify(src/"blind",PRIOR[q])
        orig = array(src/"blind/predictions.npz")
        ix = orig["main"] if q else np.arange(67)
        same(d["main"],ix)
        for k in ("ids","group","part","sha","category"):
            same(d[k],orig[k])
        same(d["pol"],orig["pol"][ix])
        same(d["h"],orig["mapping"][ix] if q else orig["h"])
        require(orig["joints"].shape==(len(ix),4,3),"pose triplets")
        same(d["uv"][:,:4],orig["joints"][:,:,:2])
        order = []
        for j,row in enumerate(ix):
            i = int(d["ids"][row])
            require(0<=i<len(public),"row")
            p = public[i]
            require(p["sha"]==d["sha"][row] and index[i]["part"]==d["part"][row],"source")
            _,pol,category = parse(p["question"])
            require(pol==d["pol"][j] and category==d["category"][row],"meaning")
            text = clean(p["question"])
            for size in (2,4):
                prompts(text,size)
            order.append(requests.setdefault(text,len(requests)))
        keys[tag] = np.array(order)
        info[tag] = dict(n=len(order),distinct=len(set(order)))
    require(sum(map(len,keys.values()))==85,"cohorts")
    out.mkdir()
    dump(out/"questions.json",list(requests))
    np.savez(out/"rows.npz",**keys)
    summary = dict(sets=info,unique=len(requests),calls=4*len(requests),
                   prompts=digest(out/"questions.json"))
    dump(out/"support.json",summary)
    print(summary)
    seal(out,version,PHOTO)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root","out"):
        cli.add_argument(k,type=Path)
    prepare(**vars(cli.parse_args()))
