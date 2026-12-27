"""Recover MQ89's hand-fixed geometric observations from VISOR training annotations.

python -B scripts/mq89_extract.py MQ88 TREE TRAIN_JSON PROBE NEW_DIR
Reads only verified sparse training annotations and archived indices. Keep rows private.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from mq8_data import digest, dump
from mq8_contacts import box
from mq8_visor import center
from mq22_source import entries, check
from mq75_contact import rectangle
from mq75_data import require
from mq88_audit import load, screening
from mq88_data import sign
import mq89_geometry as geo


PLAN = "a9303e4a8500678f99438e7ad04cbccd09708e6f1537a61ccd130fc9d810bf0d"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq89_contour/protocol.md"
PIN = "44c154ffef6d9d855e283733a1cdd21f4fc80a0805d10525ea70f8105e956a6d"
MATCH = "948077dd400019366ec4be6f68d479375420653d4a4fb1672c3dc5dbc9606e87"


def archive(path):
    require(digest(PROTOCOL) == PLAN and digest(path/"data/seal.json") == PIN and
            digest(path/"audit/matching.json") == MATCH, "protocol or source changed")
    rows, _ = load(path/"data")
    stages = screening(rows)
    pairs = json.loads((path/"audit/matching.json").read_bytes())["strict"]["clips"]
    group = {i for p in pairs for i in p}
    require(len(stages["clean"]) == 6996 and len(stages["dual"]) == 7585 and
            len(pairs) == 40 and len(group) == 80 and group <= set(stages["clean"]), "populations")
    return rows, stages, pairs


def observe(r, f, kernel):
    import math
    from mq12_visor import select
    _, hands, objects, _ = select(f)
    hands.sort(key=lambda a: center(box(a)))
    locations = [center(box(a)) for a in hands]
    require(r["hands"] == locations, "candidate change")
    hand_masks = list(map(rectangle, hands))
    targets = sorted((obj for _, obj in objects), key=lambda t: t["name"].strip().casefold())
    out = []
    for j, (v, target) in enumerate(zip(r["targets"], targets, strict=True)):
        p = center(box(target))
        require(p == v["point"] and target["name"].strip().casefold() == v["name"], "target change")
        fallback = sign((math.dist(p, locations[0])-math.dist(p, locations[1]))/1920)
        require(fallback == r["near"][j], "fallback change")
        polygons, components, masks = geo.reference(target)
        measured = geo.measure(hand_masks, masks, kernel)
        out.append(dict(measured, fallback=fallback, polygons=polygons, components=components))
    return out


def run(previous, tree, raw, cache, out):
    import cv2
    start = time.monotonic()
    cv2.setNumThreads(1)
    rows, stages, _ = archive(previous)
    kernel = geo.dilation()
    ids = sorted(set(stages["dual"] + stages["local"]))
    lookup = {(rows[i]["video"], rows[i]["image"]): i for i in ids}
    require(len(lookup) == len(ids) == 7597, "frames")
    measured = {}
    for index, (p, meta) in enumerate(entries(tree, raw, cache).values(), 1):
        blob = p.read_bytes()
        check(blob, meta)
        for f in json.loads(blob)["video_annotations"]:
            info = f["image"]
            i = lookup.pop((p.stem, info["name"]), None)
            if i is None:
                continue
            require(info["video"] == p.stem and info["subsequence"] == rows[i]["clip"], "clip")
            measured[i] = observe(rows[i], f, kernel)
        if index % 20 == 0:
            print("files", index, "processed", len(measured), "remaining", len(lookup), flush=True)
    require(not lookup and sum(map(len, measured.values())) == 15182, "missing queries")
    out.mkdir()
    with (out/"observations.json").open("x") as f:
        json.dump(measured, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    seal = dict(plan=PLAN, source=PIN, match=MATCH, observations=digest(out/"observations.json"),
                code=digest(Path(__file__)), geometry=digest(Path(geo.__file__)), cv2=cv2.__version__,
                numpy=np.__version__, seconds=time.monotonic()-start, arms=geo.HUMAN)
    dump(out/"seal.json", seal)
    print((out/"seal.json").resolve(), len(measured), seal)


def recover(folder):
    s = json.loads((folder/"seal.json").read_bytes())
    require(s["plan"] == PLAN and s["source"] == PIN and s["match"] == MATCH and
            s["code"] == digest(Path(__file__)) and s["geometry"] == digest(Path(geo.__file__)) and
            s["observations"] == digest(folder/"observations.json") and tuple(s["arms"]) == geo.HUMAN,
            "observation archive")
    return {int(i): row for i, row in json.loads((folder/"observations.json").read_bytes()).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=5, type=Path)
    run(*parser.parse_args().paths)
