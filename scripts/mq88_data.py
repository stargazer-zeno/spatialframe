"""Rejoin VISOR training masks, MQ75 controls and the actual MQ76 image cache.

python -B scripts/mq88_data.py MQ22_TRAIN TRAIN_TREE TRAIN_JSON PROBE MQ75 MQ76_INPUT NEW
Only derived private rows are written. No download, new annotation or model use.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np
from mq8_data import digest, dump
from mq75_data import SEED, SOURCE, require, read, split
from mq75_contact import decide

PLAN = "9552bf3ac9c6625251a88337ab25e86acc60cc7630f88008bc7bc2d9524ae827"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq88_binding/protocol.md"
FEATURES = "3145a5685c9d8f38d6a3bc65a147290990d1ee427e53599d0e8c206e80528450"
BOXES = "5b9a4b140bcf9c0dd757b05c78e8f3224008936424af7191842de08524661959"
INPUTS = "153628fb30b0fecd4e666c90c813f9ff481159846cbd33865907a10e56ccdac1"
TOL = 1e-10


def sign(v):
    return 0 if abs(v) <= TOL else (1 if v > 0 else -1)


def clean(name):
    return not re.search(r"\b(?:left|right|hands?|gloves?)\b", name.casefold().replace("_", " "))


def unique_classes(items, counts):
    return all(type(v) is int and v >= 0 and v not in (300, 301) and counts[v] == 1
               for v in items) and len(set(items)) == len(items)


def inventory(rows):
    return dict(frames=len(rows), people=len({r["person"] for r in rows}),
                videos=len({r["video"] for r in rows}),
                clips=len({(r["video"], r["clip"]) for r in rows}),
                queries=sum(len(r.get("targets", ())) for r in rows),
                dual=sum(len(r.get("targets", ())) == 2 for r in rows))


def rgb(raw, folder):
    from PIL import Image
    from mq76_prompts import prompts, prompt_path
    require(digest(folder/"inputs.json") == INPUTS, "old image manifest")
    files, seen, hashes = {}, Counter(), {}
    root = raw/"rgb_frames/train"
    for v in prompts(folder):
        path = prompt_path(raw, v)
        key = v["file"]
        seen[key] += 1
        if key in files:
            continue
        with Image.open(path) as im:
            require(im.size == (1920, 1080) and im.format == "JPEG", "image source")
            pic = im.convert("RGB")
            grid = np.array(pic.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            bits = np.packbits(grid[:, 1:] > grid[:, :-1])
            hashes[key] = int.from_bytes(bits.tobytes(), "big")
            files[key] = dict(sha=v["sha256"], size=path.stat().st_size,
                              pixels=sha256(pic.tobytes()).hexdigest())
    require({p.relative_to(root).as_posix() for p in root.rglob("*.jpg")} == set(files),
            "unexpected training images")
    counts = dict(files=len(files), bytes=sum(f["size"] for f in files.values()),
                  unique_files=len({f["sha"] for f in files.values()}),
                  unique_rgb=len({f["pixels"] for f in files.values()}),
                  near_pairs=sum((a ^ b).bit_count() <= 5 for a, b in combinations(hashes.values(), 2)))
    return files, seen, counts


def geometry(root):
    from mq75_score import fixed
    import mq75_contact
    features, boxes = root/"data", root/"boxes"
    require(digest(features/"seal.json") == FEATURES and digest(boxes/"seal.json") == BOXES,
            "features or boxes")
    x, y, group, fold = read(features)
    seal = json.loads((boxes/"seal.json").read_bytes())
    require(seal["output"] == digest(boxes/"boxes.npz") and seal["source"] == FEATURES
            and seal["code"] == digest(Path(mq75_contact.__file__)), "rectangle inputs")
    with np.load(boxes/"boxes.npz", allow_pickle=False) as f:
        bounds, order = f["bounds"], f["order"]
    rect = decide(bounds[..., 0], bounds[..., 1], x[..., 0])[0].astype(int)
    _, rank, _ = fixed(x)
    human = np.where(abs(rank) <= TOL, 0, np.sign(rank)).astype(int)
    return x, y, group, fold, order, rect, human


def attach(r, frame, i, data, images, counts):
    from mq12_visor import select
    from mq8_contacts import box
    from mq8_visor import center
    from mq75_data import label, raster
    x, y, _, fold, order, rect, human = data
    _, hands, targets, _ = select(frame)
    hands.sort(key=lambda h: center(box(h)))
    objects = sorted((o for _, o in targets), key=lambda o: o["name"].strip().casefold())
    n = len(objects)
    file = "/".join([r["person"], r["video"], r["image"]])
    require(order[i] == r["order"] and [center(box(h)) for h in hands] == r["hands"]
            and len(r["targets"]) == n and r["hands"][0][0] < r["hands"][1][0], "hand order")
    require(file not in images or counts[file] == n, "old query count")
    near, horizontal = [], []
    for t, obj in enumerate(objects):
        ref = r["targets"][t]
        p = center(box(obj))
        require(p == ref["point"] and obj["name"].strip().casefold() == ref["name"]
                and obj["exhaustive"] == "y" and
                label(hands, obj) == y[i, t] == 2 * (ref["side"] ^ r["order"]) - 1, "target")
        u, v = r["hands"]
        m = (math.dist(p, u)-math.dist(p, v))/1920
        require(abs(m - (x[i, t, 1, 0] - x[i, t, 0, 0])) < 1e-12, "distance")
        near.append(sign(m))
        horizontal.append(sign(p[0]-(u[0]+v[0])/2))
    classes = [o.get("class_id") for o in objects]
    ids = Counter(o.get("class_id") for o in frame["annotations"])
    usable = all(np.count_nonzero(raster(e)) > 0 for e in hands + objects)
    unique = unique_classes(classes, ids)
    names = all(clean(t["name"]) for t in r["targets"])
    z = sign(r["targets"][1]["point"][0] - r["targets"][0]["point"][0]) if n == 2 else 0
    return dict(r, file=file, local=file in images, fold=int(fold[i]), classes=classes,
                visible=usable, unique=unique, clean=names, xorder=z, evidence_verified=False,
                multi=any(sum(len(p) >= 3 for p in o["segments"]) > 1 for o in objects),
                gold=y[i, :n].astype(int).tolist(), near=near, horizontal=horizontal,
                box=rect[i, :n].tolist(), mask=human[i, :n].tolist())


def run(source, tree, raw, cache, previous, pilot, out):
    import cv2
    from mq22_contact import verify
    from mq22_source import check, entries
    cv2.setNumThreads(1)
    require(digest(PROTOCOL) == PLAN and digest(source/"seal.json") == SOURCE, "source plan")
    old, _ = verify(source)
    require(len(old) == 32857 and len({(v["video"], v["image"]) for v in old}) == len(old),
            "frame inventory")
    data = geometry(previous)
    images, counts, usage = rgb(cache, pilot)
    print("image inventory", usage, flush=True)
    keep = [r for r in old if r.get("targets")]
    group, fold = split([r["person"] for r in keep])
    require(np.array_equal(group, data[2]) and np.array_equal(fold, data[3]), "fold")
    lookup = {(r["video"], r["image"]): (i, r) for i, r in enumerate(keep)}
    rows, total = [], 0
    for f, meta in entries(tree, raw, cache).values():
        blob = f.read_bytes()
        check(blob, meta)
        for frame in json.loads(blob)["video_annotations"]:
            total += 1
            info = frame["image"]
            require(info["video"] == f.stem, "source video")
            key = f.stem, info["name"]
            if key in lookup:
                i, r = lookup.pop(key)
                require(r["clip"] == info["subsequence"] and r["person"] == f.stem.split("_")[0],
                        "source clip")
                rows.append(attach(r, frame, i, data, images, counts))
    require(not lookup and len(rows) == 11431 and total == len(old)
            and set(images) == {r["file"] for r in rows if r["local"]}, "join")
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"images.json", images)
    summary = dict(plan=PLAN, source=SOURCE, seed=SEED, features=FEATURES, boxes=BOXES, cache=INPUTS,
                   population=inventory(old), rgb=usage, code=digest(Path(__file__)),
                   rows=digest(out/"rows.json"), images=digest(out/"images.json"))
    dump(out/"seal.json", summary)
    print(out.resolve(), summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    run(*cli.parse_args().paths)
