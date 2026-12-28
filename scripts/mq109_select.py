"""Seal five selectors on MQ108 detections. Do not consult old votes or labels.

python -B scripts/mq109_select.py MQ108 MQ107 NEW
Outputs one index per method and deduplicated queues for the original MQ106 SAM runner.
"""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from mq8_data import digest, dump
from mq77_policy import require
from mq89_geometry import dilation, measure
from mq106_inputs import save
from mq106_read import human_box
from mq107_read import center
from mq108_inputs import detections
from mq108_read import proposals, output_regions, HAND, ARM

PLAN = Path(__file__).resolve().parents[1]/"reports/mq109_select/protocol.md"
NAMES = "83c0a0100ebf76ff7ad4849a51510bf84fb0acc229d82d6a184e95680954bc80"
OBJECTS = "6f4f55fbb6470653afe66ebe624569d97e6115e1ddc8260149b9a5699786606f"
MODES = "FNOGP"


def scores(raw, noun):
    """Recover original scores after clipping. Keep first for exact duplicate coordinates."""
    lookup = defaultdict(float)
    for r in raw["raw"]:
        if r["score"] > .25 and r["label"].strip().lower() == noun:
            b = tuple(min(max(0., x), lim) for x, lim in zip(r["box"], (1920, 1080)*2))
            lookup[b] = max(lookup[b], r["score"])
    c = [lookup[tuple(b)] for b in raw["boxes"]]
    require(c == sorted(c, reverse=True) and all(.25 < v <= 1 for v in c), "unmatched score")
    return c


def gap2(hand, obj):
    x, y = center(hand)
    dx = max(0., obj[0]-x, x-obj[2])
    dy = max(0., obj[1]-y, y-obj[3])
    return (dx/(hand[2]-hand[0]))**2 + (dy/(hand[3]-hand[1]))**2


def select(boxes, confidence, hands, kernel):
    require(len(boxes) == len(confidence) and len(hands) in (0, 2), "inputs")
    if not boxes or not hands:
        return dict.fromkeys(MODES, 0 if boxes else None), []
    stats = measure(list(map(human_box, hands)), list(map(human_box, boxes)), kernel)
    features = []
    for box, c, (_, a, b) in zip(boxes, confidence, stats["values"], strict=True):
        coverage = max(a/stats["den"][0], b/stats["den"][1])
        gap = min(gap2(h, box) for h in hands)
        distance = min(math.dist(center(h), center(box)) for h in hands)
        features.append(dict(F=c, N=-distance, O=coverage, G=-gap, P=c/(1+gap)))
    picks = {k: max(range(len(boxes)), key=lambda i: features[i][k]) for k in MODES}
    require(picks["F"] == 0, "confidence order")
    return picks, features


def build(old, previous, out):
    import cv2
    cv2.setNumThreads(1)
    images, raw, _ = detections(old/"names", NAMES, old/"objects2_raw", OBJECTS)
    hands, arms = proposals(previous, "hand", HAND), proposals(previous, "arm", ARM)
    kernel = dilation()
    layers, rows, changed = defaultdict(list), [], Counter()

    def request(i, index):
        im = images[i]
        return (dict(sha=im["sha"], file=im["file"], box=raw[i]["boxes"][index]), dict(i=i, rank=index))

    for i, (im, obj, h, a) in enumerate(zip(images, raw, hands, arms, strict=True)):
        require(im["sha"] == obj["sha"] == h["sha"] == a["sha"], "images")
        regions = output_regions(h["boxes"], a["boxes"])
        boxes = obj["boxes"]
        confidence = scores(obj, im["noun"])
        chosen, features = select(boxes, confidence, regions["local"], kernel)
        for k, v in chosen.items():
            changed[k] += int(v != chosen["F"])
        rows.append(dict(sha=im["sha"], regions=regions, boxes=boxes, scores=confidence,
                         selected=chosen, features=features))
        for layer, rank in enumerate(sorted({v for v in chosen.values() if v})):
            layers[layer].append(request(i, rank))
    require(len(rows) == 764 and sum(bool(r["boxes"]) for r in rows) == 680, "frame coverage")
    out.mkdir()
    dump(out/"choices.json", rows)
    pins = {"choices.json": digest(out/"choices.json")}
    batches = []
    for level, requests in sorted(layers.items()):
        used = {r["sha"] for r, _ in requests}
        sentinel = next(i for i, r in enumerate(rows) if r["sha"] not in used and r["boxes"])
        requests.append(request(sentinel, 0))
        tag = "layer"+str(level)
        save(out/tag, "visor", requests, dict(protocol=digest(PLAN), objects=OBJECTS,
             choices=pins["choices.json"], layer=level, control=sentinel, new=len(requests)-1))
        pins[tag+"/seal.json"] = digest(out/tag/"seal.json")
        batches.append(dict(tag=tag, new=len(requests)-1, control=sentinel))
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)),
              source=[NAMES, OBJECTS, HAND, ARM], batches=batches, changed=dict(changed), files=pins))
    print(out.resolve(), batches, changed, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    build(*cli.parse_args().paths)
