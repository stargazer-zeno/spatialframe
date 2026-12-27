"""Freeze detector rules before scoring, using only wrist geometry and pose routes.

python -B scripts/mq90_replay.py REQUESTS CAPTURE PIN MQ57 MQ60 MQ87 NEW
Reads pinned single-noun predictions and automatic poses. No reference boxes.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump, read
from mq23_join import iou
from mq33_inputs import WEIGHTS, DETECTOR, REVISION
from mq33_routing import suppressed
from mq77_inputs import load, seal, VIEWS
from mq77_policy import require
from mq90_detect import requests, PIN, EXT
from mq90_inputs import POSE, CPOSE, route
from mq90_rules import alternatives

VIEWS87 = "292c9a3be93906a3331c2b0e0eeaa86f2b1412417821d39752200518ea01f9ed"


def candidates(raw, name, size):
    keep, rej = suppressed(raw, name, size)
    # Recover scores on clipped, retained boxes. Coincident boxes count once.
    scores = {}
    for item in raw:
        valid, _ = suppressed([item], name, size)
        if valid:
            b, = valid
            scores[b] = max(scores.get(b, 0), item["score"])
    top = 0 if keep and sum(scores[b] == scores[keep[0]] for b in keep) == 1 else None
    return keep, rej, top


def choose(person, points, boxes, top, paired):
    if not (paired and boxes):
        return dict(S=0, P=0, U=0, votes=[])
    p, u, votes = alternatives(person, points, boxes)
    return dict(S=votes[top] if top is not None else 0, P=p, U=u, votes=votes)


def run(inputs, capture, pin, source, transfer, crossed, out):
    req = requests(inputs)
    info = seal(capture, pin)
    stats = info["metrics"]
    require(stats["inputs"] == PIN and stats["spec"] == EXT and stats["calls"] == len(req)
            and stats["revision"] == REVISION and info["code"] == digest(Path(__file__).with_name("mq90_detect.py"))
            and info["weights"] == {k: v for k, v in WEIGHTS.items() if k.startswith(DETECTOR+"/")}, "capture")
    seal(crossed/"pose", CPOSE)
    records = []
    for j, path in enumerate([source, transfer, crossed]):
        if j < 2:
            views = load(path/"blind/views.json", VIEWS[j])
            joints = load(path/"pose/joints.json", POSE[j])
        else:
            views = load(path/"panel/views.json", VIEWS87)
            joints = load(path/"pose/joints.json")
        for i, (v, p) in enumerate(zip(views, joints, strict=True)):
            require(v["sha"] == p["sha"] and p["i"] == i, "pose order")
            records.append((v["sha"], v["person"], p["joints"][9:11]))
    locked = []
    for v, raw, (sha, person, wrists) in zip(req, read(capture/"raw.jsonl"), records, strict=True):
        require(v["sha"] == raw["sha"] == sha, "order")
        boxes, rej, top = candidates(raw["raw"], v["name"], v["size"])
        require(list(map(list, boxes)) == raw["boxes"] and rej == raw["rejected"]
                and all(iou(a, b) < .7 for j, a in enumerate(boxes) for b in boxes[:j]), "NMS replay")
        state, _ = route(wrists, v["size"])
        result = choose(person, [w[:2] for w in wrists], boxes, top, state == 3)
        locked.append(dict(sha=sha, state=state, boxes=boxes, top=top, **result))
    out.mkdir()
    dump(out/"decisions.json", locked)
    dump(out/"seal.json", dict(capture=pin, metrics=stats, files={"decisions.json": digest(out/"decisions.json")}))
    print(len(locked), "sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "requests capture pin source transfer crossed out".split():
        ap.add_argument(field, type=str if field == "pin" else Path)
    run(*vars(ap.parse_args()).values())
