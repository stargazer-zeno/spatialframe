"""Offline VISOR coverage from local training annotations and optional native RGB.

Run python -B scripts/mq12_visor.py VISOR_PROBE NEW_JSON. Outputs aggregates
only. All masks are privileged diagnostic evidence, never model inputs.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from mq8_contacts import W, H, box, choose
from mq8_data import dump
from mq8_visor import center
from mq10_diagnostics import raster, windows
from mq10_evidence import neighbor

SIZE = W, H
SKIP = {"", "unknown", "other", "hand", "left hand", "right hand",
        "left glove", "right glove", "glove"}


def crops(points):
    """mq10_crops.plan hands condition. Reject unformable windows."""
    near = neighbor(points, SIZE)
    border = min(min(x,y,W-x,H-y) for x,y in points + near)
    span = max(abs(a-b) for a,b in zip(*points))
    edge = int(min(.4*min(SIZE), 2*border, 1.6*span))
    if edge < 2:
        return None
    xy = [(round(x-edge/2), round(y-edge/2)) for x,y in points]
    assert all(0 <= x <= W-edge and 0 <= y <= H-edge for x,y in xy)
    return [(x,y,x+edge,y+edge) for x,y in xy]


def select(frame):
    """Use mq8 hand and contact checks, then enumerate both objects."""
    status, picked = choose(frame)
    if picked is None:
        return status, [], [], Counter()
    entries = {e["id"]:e for e in frame["annotations"]}
    names = Counter(e["name"].strip().casefold() for e in entries.values())
    hands = [entries[picked["mask_ids"][s]] for s in ("left", "right")]
    issues, targets = Counter(), []
    for k, hand in enumerate(hands):
        obj = entries.get(hand["in_contact_object"])
        if obj is None:
            continue
        name = obj["name"].strip().casefold()
        if name in SKIP or not box(obj):
            issues["unsuitable_object"] += 1
        elif names[name] != 1:
            issues["duplicate_name"] += 1
        elif obj.get("exhaustive") != "y":
            issues["not_exhaustive"] += 1
        else:
            targets.append((k,obj))
    return status, hands, targets, issues


def eccentricity(mask, rect):
    x,y,u,v = rect
    rows,cols = np.nonzero(mask[y:v,x:u])
    if not rows.size:
        return None
    return math.hypot((cols.mean()+.5)/(u-x)-.5, (rows.mean()+.5)/(v-y)-.5)


def assess(hands, targets):
    points = [center(box(e)) for e in hands]
    rects = crops(points)
    if rects is None:
        return []
    edge = rects[0][2] - rects[0][0]
    area = edge*edge
    hand = np.array([windows(raster([e],SIZE),rects) for e in hands])
    overlap = all(abs(a-b)<edge for a,b in zip(rects[0][:2],rects[1][:2]))
    cross = bool(hand[0,1] or hand[1,0])
    both = bool(min(hand.diagonal())*100 >= area)
    result = []
    for k,obj in targets:
        mask = raster([obj], SIZE)
        vals = list(map(int, windows(mask,rects)))
        lo,hi = sorted(vals)
        ecc = [eccentricity(mask,r) for r in rects]
        diff = float(ecc[1-k]-ecc[k]) if lo else None
        result.append(dict(name=obj["name"].strip().casefold(),
            any=lo>0, main=lo*100>=area, five=lo*20>=area,
            own=both, overlap=overlap, cross=cross, edge=edge,
            area_close=lo>0 and hi<=2*lo,
            ecc_close=diff is not None and abs(diff)<=.1,
            larger=vals[k]-vals[1-k], central=diff, left=points[1-k][0]-points[k][0],
            lower=points[k][1]-points[1-k][1],
            left_anatomy=1-2*k, min_fraction=lo/area, ratio=hi/lo if lo else None))
    return result


def levels(r):
    if not r["any"]:
        return []
    out = ["any"]
    if r["main"]:
        out.append("main")
        if r["five"]:
            out.append("five")
        if r["own"] and not r["cross"] and not r["overlap"]:
            out.append("clean")
            if r["area_close"]:
                out.append("balanced_area")
                if r["ecc_close"]:
                    out.append("strict")
    return out


def cluster(items):
    ids = Counter((r["video"],r["id"]) for r in items)
    by_part = Counter(r["person"] for r in items)
    by_clip = Counter((r["video"],r["clip"]) for r in items)
    return dict(records=len(items), frames=len(ids), double_frames=sum(n==2 for n in ids.values()),
                people=len(by_part), videos=len(set(r["video"] for r in items)), clips=len(by_clip),
                names=len(set(r["name"] for r in items)),
                per_person=sorted(by_part.values(),reverse=True),
                per_clip=sorted(by_clip.values(),reverse=True))


def stats(items):
    out = cluster(items)
    if not items:
        return out
    def votes(field):
        v = [r[field] for r in items if r[field] is not None]
        win = sum(float(t)>1e-12 for t in v)
        loss = sum(float(t)<-1e-12 for t in v)
        return [win, len(v)-win-loss, loss]
    out["wins_ties_losses"] = {k:votes(k) for k in
                                ("larger","central","left","lower","left_anatomy")}
    out["flags"] = {k:sum(bool(r[k]) for r in items) for k in
                    ("own","overlap","cross","area_close","ecc_close")}
    for k in ("edge", "min_fraction", "ratio"):
        v = [r[k] for r in items if r[k] is not None]
        if v:
            out[k+"_min_median_max"] = [round(float(f(v)),6) for f in (min,np.median,max)]
    return out


def inventory(raw):
    docs = sorted((raw/"annotations/train").glob("*.json"))
    if not docs:
        raise ValueError("No local training annotations")
    files = sorted((raw/"rgb_frames/train").glob("*/*/*.jpg"))
    seen = set()
    sources = sha256()
    records = []
    flow = {k:Counter() for k in ("all","rgb")}
    reject = {k:Counter() for k in flow}
    issues = {k:Counter() for k in flow}
    for fn in docs:
        content = fn.read_bytes()
        sources.update(sha256(content).digest())
        video = fn.stem
        person = video.split("_")[0]
        for f in json.loads(content)["video_annotations"]:
            im = f["image"]
            assert im["video"]==video and im["image_path"]==video+"/"+im["name"]
            assert Path(im["name"]).name==im["name"]
            img = raw/"rgb_frames/train"/person/im["image_path"]
            assert img not in seen
            seen.add(img)
            rgb = img.is_file()
            if rgb:
                with Image.open(img) as image:
                    assert image.format=="JPEG" and image.size==SIZE
                    image.load()
                sources.update(sha256(img.read_bytes()).digest())
            status,hands,targets,bad = select(f)
            rows = assess(hands,targets) if targets else []
            for scope in (["all","rgb"] if rgb else ["all"]):
                if status!="eligible":
                    reject[scope][status] += 1
                issues[scope].update(bad)
                flow[scope].update(dict(frames=1, eligible_frames=int(status=="eligible"),
                    target_frames=int(bool(targets)),targets=len(targets),
                    formable_frames=int(bool(rows)),formable_records=len(rows)))
            for r in rows:
                records.append(dict(r,person=person,video=video,id=im["name"],
                                    clip=im["subsequence"],rgb=rgb))
    assert set(files)=={p for p in seen if p.is_file()}
    output = dict(train_json=len(docs),jpeg=len(files),input_sha256=sources.hexdigest(),
                  frame_flow=flow,frame_rejects=reject,object_rejects=issues)
    for scope in flow:
        selected = [r for r in records if scope=="all" or r["rgb"]]
        output[scope] = {"formable":cluster(selected)}
        for level in ("any","main","five","clean","balanced_area","strict"):
            output[scope][level] = stats([r for r in selected if level in levels(r)])
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    output = inventory(args.raw)
    dump(args.output,output)
    print(json.dumps(output,sort_keys=True,allow_nan=False))
