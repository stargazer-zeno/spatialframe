"""Transfer five fixed object selectors to HICO train poses before linking answers.

python -B scripts/mq110_select.py MQ90 CAPTURE MQ57 MQ60 MQ87 MQ106 HANDS PIN OUT
Only detector/pose inputs and past blind votes. No HAKE or target references.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation, measure
from mq90_inputs import route
from mq90_rules import vote
from mq106_inputs import DINO, IMAGES, POSE, fingers
from mq106_read import grid_box, human_box, nearest
from mq107_read import center
from mq109_select import MODES, gap2
import mq110_detect as detector

OLD = "f2aa45e4b63a10d8ebd30da6b1d98f4a8f6404b7b0d5200b406ccd97d9ee6b4c"
SOURCES = ("pose", "hand")


def pose_boxes(points, size):
    z = np.asarray(points, dtype=float)
    require(z.shape == (133, 3) and np.isfinite(z).all(), "pose")
    boxes = []
    for hand in z[91:].reshape(2, 21, 3):
        xy = hand[:, :2]
        pts = xy[(hand[:, 2] >= .5) & ((xy >= 0) & (xy < size)).all(1)]
        if len(pts) < 5 or (pts.min(0) == pts.max(0)).any():
            return []
        boxes.append(pts.min(0).tolist()+pts.max(0).tolist())
    return boxes


def recover(raw, noun, size):
    boxes, rejected = suppressed(raw["raw"], noun, size)
    require([list(b) for b in boxes] == raw["boxes"] and raw["rejected"] == rejected, "NMS")
    scores = {}
    for d in raw["raw"]:
        valid, _ = suppressed([d], noun, size)
        if valid:
            b, = valid
            scores[b] = max(d["score"], scores.get(b, 0))
    confidence = [scores[b] for b in boxes]
    require(confidence == sorted(confidence, reverse=True), "score order")
    return raw["boxes"], confidence


def canvas(box, size):
    w, h = size
    scale = min(1920/w, 1080/h)
    offsets = ((1920-w*scale)/2, (1080-h*scale)/2)
    return [v*scale+d for v, d in zip(box, offsets*2, strict=True)]


def rank(boxes, scores, hands, size, kernel):
    if not boxes or not hands:
        return dict.fromkeys(MODES, 0 if boxes else None)
    require(len(hands) == 2 and len(boxes) == len(scores), "selector input")
    masks = [human_box(canvas(b, size)) for b in hands+boxes]
    stats = measure(masks[:2], masks[2:], kernel)
    features = []
    for b, c, (_, x, y) in zip(boxes, scores, stats["values"], strict=True):
        gap = min(gap2(h, b) for h in hands)
        near = min(math.dist(center(h), center(b)) for h in hands)
        overlap = max(x/stats["den"][0], y/stats["den"][1])
        features.append(dict(F=c, N=-near, O=overlap, G=-gap, P=c/(1+gap)))
    return {k: max(range(len(boxes)), key=lambda i: features[i][k]) for k in MODES}


def votes(points, boxes, size):
    wrists = [p[:2] for p in points[9:11]]
    tips = fingers(points, size) or [[p] for p in wrists]
    main = [vote(wrists, b) for b in boxes]
    other = [nearest(tips, grid_box(size, b), w) for b, w in zip(boxes, main, strict=True)]
    return dict(wrist=main, tips=other)


def build(prev, capture, source, transfer, crossed, prior, hands, pin, out):
    import cv2
    cv2.setNumThreads(1)
    kernel = dilation()
    replay = seal(prev/"replay", DINO)
    seal(capture, replay["capture"])
    seal(prior/"hico_blind", OLD)
    info = seal(hands, pin)
    require(info["inputs"] == detector.INPUT and info["code"] == digest(Path(detector.__file__))
            and info["plan"] == digest(detector.PLAN), "hand capture")
    auto = read(hands/"raw.jsonl")
    old = load(prior/"hico_blind/votes.json")
    mapping = {}
    for r, d, v in zip(detector.requests(prior/"hico"), auto, old, strict=True):
        require(r["sha"] == d["sha"] == v["sha"], "hand order")
        mapping[r["sha"]] = d, v
    joints = [row for folder, sha in zip((source, transfer, crossed), POSE, strict=True)
              for row in load(folder/"pose/joints.json", sha)]
    inputs = load(prev/"requests.json", IMAGES)
    records = load(prev/"replay/decisions.json")
    rows = []
    for i, (r, d, p, z) in enumerate(zip(inputs, read(capture/"raw.jsonl"), joints, records, strict=True)):
        sha, size, points = r["sha"], r["size"], p["joints"]
        require(sha == d["sha"] == p["sha"] == z["sha"], "pose alignment")
        boxes, scores = recover(d, r["name"], size)
        top = 0 if scores and scores.count(scores[0]) == 1 else None
        state, _ = route(points[9:11], size)
        require(boxes == z["boxes"] and top == z["top"] and state == z["state"], "old route")
        enabled = state == 3 and top == 0
        regions = {s: [] for s in SOURCES}
        readouts = dict(wrist=[], tips=[])
        if enabled:
            det, v = mapping.pop(sha)
            hh, _ = recover(det, "hand", size)
            if len(hh) >= 2 and center(hh[0])[0] != center(hh[1])[0]:
                regions["hand"] = hh[:2]
            regions["pose"] = pose_boxes(points, size)
            readouts = votes(points, boxes, size)
            require(i == v["i"] and readouts["wrist"] == z["votes"] and
                    readouts["wrist"][0] == v["votes"]["O"] == z["S"] and
                    readouts["tips"][0] == v["votes"]["tip_B"], "old blind votes")
        else:
            require(z["S"] == 0 and top == (0 if boxes else None), "unexpected tied top")
        picks = {s: rank(boxes, scores, h, size, kernel) for s, h in regions.items()}
        rows.append(dict(sha=sha, enabled=enabled, regions=regions, scores=scores,
                         picks=picks, votes=readouts))
    require(not mapping and len(rows) == 422, "missing images")
    out.mkdir()
    dump(out/"choices.json", rows)
    dump(out/"seal.json", dict(protocol=digest(detector.PLAN), selector=digest(Path(__file__)),
         hand=pin, old=OLD, poses=POSE, replay=DINO, objects=replay["capture"],
         files={"choices.json": digest(out/"choices.json")}))
    for s in SOURCES:
        print(s, sum(bool(r["regions"][s]) for r in rows),
              {k: sum(r["picks"][s][k] != r["picks"][s]["F"] for r in rows) for k in MODES})
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "prev capture source transfer crossed prior hands pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    build(*vars(parser.parse_args()).values())
