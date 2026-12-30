"""MQ155 person selection from sealed score-ordered detections, with no references.

python -B scripts/mq155_choose.py MQ154_IMAGES MQ154_DETECT NEW
Writes private choices and their seal. Pass only that seal's digest to scoring.
"""
import argparse
from itertools import permutations
from math import dist
from pathlib import Path
from time import perf_counter

from mq8_data import digest, dump, read
from mq32_subject import area, center, intersect
from mq33_routing import suppressed
from mq77_inputs import seal
from mq77_policy import require
from mq154_assign import select, unique
from mq154_detect import requests

BASE = Path(__file__).resolve().parents[1]
SPEC = BASE/"reports/mq155_actors/protocol.md"
PLAN = "eda1ae0045b395bebf079c03c8c48bc00ddbd1afcc2fcc5341f0df531202d543"
IMAGES = "84e8877ce2b0c5804040845d0069a25d4224c70b2ddd1bfe5f76dfc0b8da640a"
DETECT = "54ff3fabd0abb8107a0e0f164a92549e801d7ddee141abc4349b63f8399af92d"
POLICIES = ("score", "area", "nearest", "support", "mirror")
ALLOCATION = ("horizontal", "cover", "fallback")


def reflect(boxes, width):
    return [(width-x1, y0, width-x0, y1) for x0, y0, x1, y1 in boxes]


def affinity(person, obj):
    return intersect(person, obj)/area(obj), -dist(center(person), center(obj))


def conditioned(people, anchors, use_overlap):
    """Return the unordered best pair in detection rank order, discarding assignments."""
    if min(len(people), len(anchors)) < 2:
        return tuple(range(min(2, len(people))))
    require(len(anchors) == 2, "top two anchors")
    left, right = [[affinity(p, b) for p in people] for b in anchors]
    def key(pair):
        i, j = pair
        c0, d0 = left[i]
        c1, d1 = right[j]
        return (-(c0+c1) if use_overlap else 0, -(d0+d1), tuple(sorted(pair)))
    return tuple(sorted(min(permutations(range(len(people)), 2), key=key)))


def propose(people, objects, width):
    top = objects[:2]
    ids = range(len(people))
    return dict(score=tuple(ids[:2]),
                area=tuple(sorted(sorted(ids, key=lambda i: (-area(people[i]), i))[:2])),
                nearest=conditioned(people, top, False),
                support=conditioned(people, top, True),
                mirror=conditioned(people, reflect(top, width), True))


def assign(people, objects):
    choices = select(people, objects)
    horizontal, cover = choices["horizontal"], choices["cover"]
    fallback = horizontal if None not in horizontal else cover
    if len(people) == 1:
        # The second slot stays empty. No fabricated query or reference is used.
        fallback = unique(range(len(objects)), lambda i: affinity(people[0], objects[i])), None
    return dict(horizontal=horizontal, cover=cover, fallback=fallback)


def replay(record, prompt, size):
    boxes, rejected = suppressed(record["raw"], prompt, size)
    require([list(b) for b in boxes] == record["boxes"] and rejected == record["rejected"],
            "unexpected postprocessing")
    return boxes


def decide(people, objects, width):
    pairs = propose(people, objects, width)
    require(len(set(people)) == len(people) and len(set(objects)) == len(objects), "duplicate")
    result = {}
    for name, idx in pairs.items():
        selected = [people[i] for i in idx]
        require(len(set(idx)) == len(selected) == min(2, len(people)), "actor count")
        actions = assign(selected, objects)
        if len(idx) == 2:
            reverse = assign(selected[::-1], objects)
            require(all(actions[k] == reverse[k][::-1] for k in ALLOCATION), "actor order")
        result[name] = dict(indices=idx, actions=actions)
    require(conditioned(people, objects[:2][::-1], True) == pairs["support"], "anchor order")
    return result


def run(images, detect, out):
    start = perf_counter()
    require(digest(SPEC) == PLAN, "plan")
    views = requests(images, IMAGES)
    meta = seal(detect, DETECT)
    require(meta["inputs"] == IMAGES and len(views) == 48 and meta["metrics"]["calls"] == 96,
            "source budget")
    decisions = []
    for request, row in zip(views, read(detect/"raw.jsonl"), strict=True):
        require(request["sha"] == row["sha"], "alignment")
        size = request["size"]
        people = replay(row["actors"], "person", size)
        objects = replay(row["objects"], request["noun"], size)
        decisions.append(dict(sha=row["sha"], people=people, objects=objects,
                              choices=decide(people, objects, size[0])))
    out.mkdir()
    dump(out/"choices.json", decisions)
    dump(out/"seal.json", dict(images=IMAGES, detect=DETECT, plan=PLAN, code=digest(Path(__file__)),
                              files={"choices.json": digest(out/"choices.json")}))
    print("choices", len(decisions), "seconds", round(perf_counter()-start, 4))
    print("seal", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in "images detect out".split():
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
