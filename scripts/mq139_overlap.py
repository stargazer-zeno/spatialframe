"""Check source, pixel, candidate and prompt overlap for MQ139. No labels.

python -B scripts/mq139_overlap.py DATA PIN NEW
Save private edges and frozen group labels. Only overlap.json is aggregate.
"""
import argparse
from collections import Counter
from itertools import combinations, combinations_with_replacement
from pathlib import Path

from mq8_data import digest,dump,read
from mq77_inputs import seal,load
from mq77_policy import require
import mq139_inventory as inv


def data(folder,pin):
    info = seal(folder,pin)
    require(info["code"] == digest(Path(inv.__file__)) and info["plan"] == digest(inv.PLAN)
            and info["public"] == inv.PINS and info["legacy"] == inv.DEC and info["native"] == inv.MANIFEST,
            "provenance")
    rows = load(folder/"links.json")
    images = read(folder/"images.jsonl")
    index = {x["sha"]:x for x in images}
    require(len(index)==len(images) and set(index)=={r["sha"] for sub in rows.values() for r in sub},
            "image inventory")
    for sub in rows.values():
        for r in sub:
            r["pixel"] = index[r["sha"]]["pixel"]
    return rows,index


def fields(a,b,keys):
    out = {}
    for k in keys:
        common = {r[k] for r in a} & {r[k] for r in b}
        out[k] = dict(unique=len(common),first=sum(r[k] in common for r in a),
                      second=sum(r[k] in common for r in b))
    return out


def raw_splits():
    table = list(inv.legacy().values())
    parts = {k:[r for r in table if r["legacy_split"]==k] for k in ("train","val","test")}
    return {a+"_"+b:fields(parts[a],parts[b],("source_group","sha256")) for a,b in combinations(parts,2)}


def edges(index):
    # Check the two mirror directions even if resampling is asymmetric.
    hits=[]
    for (h,a),(k,b) in combinations(index.items(),2):
        dist = (a["bits"]^b["bits"]).bit_count()
        old = (a["basic"]^b["basic"]).bit_count()
        flip = min((a["mirror"]^b["basic"]).bit_count(),(a["basic"]^b["mirror"]).bit_count())
        if dist<=5 or min(old,flip)<=4 or a["pixel"]==b["pixel"]:
            hits.append(dict(a=h,b=k,lanczos=dist,ordinary=old,mirror=flip,same_rgb=a["pixel"]==b["pixel"]))
    return hits


def groups(rows,hits,keys):
    ids, parent = {}, {}
    def root(x):
        parent.setdefault(x,x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def link(a,b):
        u,v = root(a),root(b)
        parent[max(u,v)] = min(u,v)
    for r in rows:
        h = r["sha"]
        for k in keys:
            link(h, ids.setdefault((k,r[k]),h))
    for pair in hits:
        link(pair["a"],pair["b"])
    return [root(r["sha"]) for r in rows]


def describe(rows,index,hits):
    flat = [r for s in inv.COUNTS for r in rows[s]]
    key = ("source","pixel")
    for name,extra,keys in [("primary",[],key),("near",hits,key),("wording",[],key+("question",)),
                            ("combined",hits,key+("question",))]:
        for r,g in zip(flat,groups(flat,extra,keys),strict=True):
            r[name] = g
    keys = ("sha","pixel","legacy","source","question","primary","near","wording","combined")
    within = {}
    for s,x in rows.items():
        within[s] = dict(n=len(x),distinct={k:len({r[k] for r in x}) for k in keys},
                         largest={k:max(Counter(r[k] for r in x).values()) for k in keys})
    cross = {a+"_"+b:fields(rows[a],rows[b],keys) for a,b in combinations(inv.COUNTS,2)}
    cross["train_dev_to_test"] = fields(rows["train"]+rows["dev"],rows["test"],keys)
    owner={r["sha"]:s for s,x in rows.items() for r in x}
    require(len(owner)==sum(len({r["sha"] for r in x}) for x in rows.values()), "cross-split bytes")
    totals = {}
    for a,b in combinations_with_replacement(inv.COUNTS,2):
        batch = [e for e in hits if {owner[e["a"]],owner[e["b"]]}=={a,b}]
        totals[a+"_"+b] = dict(total=len(batch),lanczos=sum(e["lanczos"]<=5 for e in batch),
            ordinary=sum(e["ordinary"]<=4 for e in batch),mirror=sum(e["mirror"]<=4 for e in batch),
            equal_pixel=sum(e["same_rgb"] for e in batch))
    return dict(unique_images=len(index),within=within,overlap=cross,near_pairs=totals,official=raw_splits())


def main(folder,pin,out):
    rows,index = data(folder,pin)
    hits = edges(index)
    summary = describe(rows,index,hits)
    out.mkdir()
    dump(out/"edges.json",hits)
    dump(out/"groups.json",{s:[{k:r[k] for k in ("uid","primary","near","wording","combined")}
                                for r in x] for s,x in rows.items()})
    dump(out/"overlap.json",summary)
    dump(out/"seal.json",dict(data=pin,code=digest(Path(__file__)), files={
        k:digest(out/k) for k in ("edges.json","groups.json","overlap.json")}))
    print(summary["within"]["test"],summary["near_pairs"],summary["overlap"]["train_test"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("pin")
    cli.add_argument("out",type=Path)
    main(**vars(cli.parse_args()))
