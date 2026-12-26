"""Supplementary, post-inventory VISOR contact-only checks.

Usage: python -B scripts/mq22_local.py TREE ROOT EXTRACTED MQ16_PLAN SUMMARY OUT NEW.json [--reuse MQ8].
The local OUT holds detailed records. Publish only NEW.json. No RGB or model.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

from mq8_data import checked, digest, dump
from mq10_diagnostics import raster
from mq12_visor import assess, box, center, levels, select, SIZE
from mq22_contact import PLAN, overlap, verify, vocabulary
from mq22_source import check, entries, require


def dilate(mask):
    """Separable 7-by-7 max filter on binary pixels, zero outside the image."""
    a = mask.astype(bool,copy=False)
    for axis in (0,1):
        src = np.moveaxis(a,axis,0)
        padded = np.pad(src,((3,3),(0,0)),constant_values=False)
        out = np.zeros_like(src)
        for j in range(7):
            np.logical_or(out,padded[j:j+len(src)],out=out)
        a = np.moveaxis(out,0,axis)
    return a


def signals(frame,expected):
    status,hands,targets,_ = select(frame)
    require(status=="eligible","bad frame")
    found = [r for r in expected["targets"] if "strict" in r["levels"]]
    require(expected["order"] is not None,"tied screen order")
    crops = assess(hands,targets)
    masks = [raster([h],SIZE) for h in hands]
    values = []
    for (k,obj),v in zip(targets,crops):
        if "strict" not in levels(v):
            continue
        require(v["area_close"] and v["ecc_close"] and v["ratio"]<=2 and
                abs(v["central"])<=.1 and v["min_fraction"]>=.01,"wrong windows")
        point = center(box(obj))
        distances = [math.dist(point,center(box(h))) for h in hands]
        near = dilate(raster([obj],SIZE))
        touch = [int(np.count_nonzero(near&m)) for m in masks]
        evidence = dict(distance=distances[1-k]-distances[k],area=v["larger"],
                        central=v["central"],lower=v["lower"],adjacent=touch[k]-touch[1-k])
        values.append(dict(video=expected["video"],person=expected["person"],clip=expected["clip"],
                           image=expected["image"],name=v["name"],screen=k^expected["order"],
                           side=k,evidence=evidence))
    require(sorted((r["name"],r["side"]) for r in values)==[(r["name"],r["side"]) for r in found],
            "strict target mismatch")
    return values


def capacity(rows,field):
    """Distinct resources per name. A source cannot reappear across screen sides."""
    groups = defaultdict(lambda:[set(),set()])
    for r in rows:
        groups[r["name"]][r["screen"]].add(r[field])
    counts = Counter()
    for name,(a,b) in groups.items():
        if field=="person":
            # Complete bipartite choices between the two sides except identical IDs.
            # A person appearing on both sides can be assigned to either, at most once.
            counts[name] = min(len(a),len(b),len(a|b)//2)
            continue
        # A video or frame can have observations on both sides. Choose only one side
        # per resource. Grouping by participant forbids any within-person pair.
        by_person = defaultdict(lambda:[0,0,0])
        for key in a|b:
            person = key.split("_")[0]
            by_person[person][2 if key in a and key in b else int(key in b)] += 1
        # If m pairs exist, no participant contributes >m resources. These capacity
        # limits plus both side totals are sufficient by a three-layer flow cut.
        feasible = 0
        for m in range(1,min(len(a),len(b),len(a|b)//2)+1):
            ab = list(by_person.values())
            if sum(min(m,x+y+z) for x,y,z in ab)<2*m:
                break
            if min(sum(min(m,g[j]+g[2]) for g in ab) for j in (0,1))<m:
                break
            feasible = m
        counts[name] = feasible
    return dict(names=sum(n>0 for n in counts.values()),pairs=sum(counts.values()))


def summary(rows):
    signs = {}
    for method in ("distance","area","central","lower","adjacent"):
        d = [r["evidence"][method] for r in rows]
        signs[method] = [sum(v>1e-10 for v in d),sum(abs(v)<=1e-10 for v in d),sum(v< -1e-10 for v in d)]
    return dict(records=len(rows),frames=len({r["image"] for r in rows}),
                people=len({r["person"] for r in rows}),videos=len({r["video"] for r in rows}),
                names=len({r["name"] for r in rows}),screen_left=sum(r["screen"]==0 for r in rows),
                hands_left=sum(r["side"]==0 for r in rows),wins_ties_losses=signs,
                matching={k:capacity(rows,k) for k in ("image","video","person")})


def run(tree,root,reuse,source,plan,prior,out):
    frames,seal = verify(source)
    previous = json.loads(prior.read_bytes())
    require(previous["rows"]==seal["files"]["rows.jsonl"] and
            json.loads((plan/"seal.json").read_bytes())["files"]==PLAN,"different input")
    public,idx = [checked(plan,k,"seal.json") for k in PLAN]
    q = [r["question"] for r,i in zip(public,idx) if i["part"]=="hand"]
    hold = [s for s in q if re.search(r"\b(hold|holds|held|holding)\b",s,re.I)]
    require(len(q)==324 and len(hold)==previous["mirror"]["any"]["groups"]["hold"]["n"],"question drift")
    subset = defaultdict(dict)
    for f in frames:
        if any("strict" in t["levels"] for t in f.get("targets",[])):
            subset[f["video"]][f["image"]] = f
    inputs = entries(tree,root,reuse)
    records = []
    for key,selected in sorted(subset.items()):
        file,meta = inputs[key+".json"]
        raw = file.read_bytes()
        check(raw,meta)
        for f in json.loads(raw)["video_annotations"]:
            im = f["image"]["name"]
            if im in selected:
                r = selected.pop(im)
                require(im.startswith(r["person"]+"_") and key.startswith(r["person"]+"_"),"source key")
                records.extend(signals(f,r))
        require(not selected,"missing frame")
    require(len(records)==previous["total"]["windows"]["strict"]["targets"],"coverage drift")
    def vocab(name):
        sample = dict(order=0,targets=[dict(name=name,side=0)])
        return vocabulary([sample],False,False,False)
    names = {r["name"] for r in records}
    link = {name for name in names if overlap(hold,vocab(name))["matched_names"]}
    linked = [r for r in records if r["name"] in link]
    def difficult(rows):
        return [r for r in rows if max(r["evidence"][k] for k in ("distance","adjacent"))<=1e-10]
    dump(out,records)
    return dict(code=digest(Path(__file__)),source=digest(prior),records=digest(out),
                strict=summary(records),hold_words=summary(linked),miss=summary(difficult(records)),
                hold_miss=summary(difficult(linked)),overlap=overlap(q,set().union(*(vocab(n) for n in names))))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("tree","root","source","plan","prior","out","summary"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--reuse",type=Path)
    args = cli.parse_args()
    stats = run(args.tree,args.root,args.reuse,args.source,args.plan,args.prior,args.out)
    dump(args.summary,stats)
    print(stats["strict"])
    print(stats["hold_words"])
