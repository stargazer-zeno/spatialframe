"""Deterministic MQ33 routing and label-free statistics for capture and replay.

All positions are diagnostics under assumed people. No subject is certified.
"""
from collections import Counter, defaultdict
import math

import numpy as np

from mq23_join import iou
from mq31_chains import extract, locate
from mq32_subject import POLICIES, propose, rank
from mq33_inputs import ensure

STRATEGIES = ("frame", *POLICIES, "question")
MARKERS = ("middle", "ankle", "margin")
MAX_PEOPLE = 8


def suppressed(detections, name, size):
    """Clip, reject unmatched output and suppress duplicates per class."""
    valid, rejected = [], Counter()
    for d in detections:
        box, value, label = d["box"], d["score"], d["label"]
        ensure(len(box) == 4 and all(map(math.isfinite, box)) and 0 <= value <= 1
               and isinstance(label, str), "malformed detection")
        if value <= .25 or label.strip().lower() != name.replace("_", " "):
            rejected["score_or_label"] += 1
            continue
        b = tuple(min(max(0., x), lim) for x, lim in zip(box, tuple(size)*2))
        if b[0] >= b[2] or b[1] >= b[3]:
            rejected["empty"] += 1
            continue
        valid.append((-value, b))
    keep = []
    for _, b in sorted(valid):
        if any(iou(b, prev) >= .7 for prev in keep):
            rejected["duplicate"] += 1
        else:
            keep.append(b)
    return keep, dict(rejected)


def regions(req, raw, size):
    noun = req["noun"]
    keys = ["person"] + ([noun] if noun else [])
    ensure(set(raw) == set(keys), "detection categories mismatch")
    det, rejected = {}, {}
    for name in keys:
        det[name], rejected[name] = suppressed(raw[name], name, size)
    people = det["person"]
    return [(0, 0, *size), *people[:MAX_PEOPLE]], dict(
        people=len(people), objects=det.get(noun, []), rejected=rejected)


def choose(policy, question, req, boxes, info):
    """Return 0 for the frame, a 1-based detection index, or a reason."""
    if policy == "frame":
        return 0, "frame"
    people, objects = boxes[1:], info["objects"]
    cue, noun = req["cue"], req["noun"]
    if policy in ("nearest", "overlap") and not noun:
        return None, "no_object_request"
    if info["people"] > MAX_PEOPLE:
        return None, "person_overflow"
    if not people:
        return None, "no_person"
    if policy == "question":
        if cue in ("other", "attire", "depth_or_center", "unclear_gear"):
            return None, "unsupported_"+cue
        if cue == "plain" and len(people) != 1:
            return None, "multi_person"
        if cue in ("leftmost", "rightmost") and len(people) < 2:
            return None, "no_comparison"
    if noun and policy in ("nearest", "overlap", "question") and len(objects) != 1:
        return None, "multi_object" if objects else "no_object"
    size = boxes[0][2:]
    if policy == "question":
        result = propose(question, people, size, {noun: objects} if noun else {}, eligible=True)
    else:
        result = rank(people, size, policy, objects[0] if len(objects) == 1 else None)
    if result is None:
        return None, "tie"
    return 1+people.index(result), "proposal"


def analyze(row, record):
    i, im, act, req = row
    ensure(record["i"] == i and record["sha"] == im["sha"], "row binding")
    boxes, info = regions(req, record["det"], im["size"])
    ensure([list(b) for b in boxes] == record["boxes"], "box order")
    poses = np.asarray(record["joints"], dtype=float)
    ensure(poses.shape == (len(boxes), 133, 3) and np.isfinite(poses).all(), "pose layout")
    bodies = [extract(p.tolist(), im["size"], "coco133") for p in poses]
    info.update(subject_verified=False, fallback="H", selection={}, marks={})
    anonymous = {}
    for k in STRATEGIES:
        j, why = choose(k, act["question"], req, boxes, info)
        info["selection"][k] = dict(index=j, reason=why)
        info["marks"][k], anonymous[k] = {}, {}
        for m in MARKERS:
            if j is None:
                points, detail = (), {"reason": why}
            else:
                # Conditional on that single candidate only. Never certify an identity.
                points, detail = locate([bodies[j]], im["size"], act["part"], m, resolved=True)
            info["marks"][k][m] = detail
            anonymous[k][m] = [list(p) for p in points]
    return anonymous, info


def summary(rows, diagnostics):
    ensure(len(rows) == len(diagnostics), "row count")
    counts = defaultdict(Counter)
    for row, d in zip(rows, diagnostics):
        ensure(d["subject_verified"] is False and d["fallback"] == "H", "uncertified")
        for group in ("all", row[2]["part"], "cue_"+row[3]["cue"]):
            c = counts[group]
            c["n"] += 1
            c["n_people_"+str(d["people"])] += 1
            c["detector_calls"] += 1 + int(bool(row[3]["noun"]))
            c["pose_crops"] += 1 + min(MAX_PEOPLE, d["people"])
            if row[3]["noun"]:
                c["n_objects_"+str(len(d["objects"]))] += 1
            for k, choice in d["selection"].items():
                c[k+"/"+choice["reason"]] += 1
                a, b = choice["index"], d["selection"]["question"]["index"]
                if k not in ("question", "frame") and a is not None and b is not None:
                    c[k+"/paired"] += 1
                    c[k+"/different"] += int(a != b)
                for m, result in d["marks"][k].items():
                    c[k+"/"+m+"/"+result["reason"]] += 1
                    if m == "middle" and "order" in result:
                        c[k+"/order_"+result["order"]] += 1
    return dict(counts)
