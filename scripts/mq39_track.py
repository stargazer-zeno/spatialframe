"""Pose continuity diagnostics for mq39_check and mq39_capture.

Compare original-image coordinates only. No question or answer enters linking.
"""
from collections import Counter, defaultdict
from math import dist, hypot
from statistics import median

import numpy as np

from mq8_data import candidate, pair
from mq33_inputs import ensure
from mq33_routing import choose, regions, MAX_PEOPLE
from mq37_source import state_of

PAIRS = ((5, 6), (7, 8), (11, 12))
STATES = {-1: "left", 1: "right", 0: "none", 2: "close", 3: "pair"}
REQUEST = dict(noun=None, cue="plain")


def link(a, b, size):
    def valid(p):
        return p[2] >= .5 and 0 <= p[0] < size[0] and 0 <= p[1] < size[1]

    ids = [i for i in (0, 5, 6, 7, 8, 11, 12) if valid(a[i]) and valid(b[i])]
    both = [(i, j) for i, j in PAIRS if i in ids and j in ids]
    result = dict(n=len(ids), bilateral=len(both), status="insufficient")
    if len(ids) < 3 or not both:
        return result
    scale = hypot(*size)
    d = {i: dist(a[i][:2], b[i][:2])/scale for i in ids}
    direct = median(d.values())
    margin = median(dist(a[i][:2], b[j][:2])/scale for x, y in both
                    for i, j in ((x, y), (y, x))) - median(d[i] for p in both for i in p)
    status = "displaced" if direct > .05 else "uncertain" if margin <= .02 else "clear"
    return dict(result, status=status, median=direct, margin=margin)


def retained(a, b, size):
    new = [candidate(b, s, *size) for s in (0, 1)]
    old = [candidate(a, s, *size) for s in (0, 1)]
    if not any(old):
        return "no_reference"
    for s, p in enumerate(old):
        if p is None:
            continue
        if not new[s] or dist(p, new[s]) > .05*hypot(*size):
            return "missing_or_moved"
        if new[1-s] and dist(p, new[s]) >= dist(p, new[1-s]):
            return "side_conflict"
    return "retained"


def unique(links, count):
    if count > MAX_PEOPLE:
        return None, "overflow"
    candidates = [j for j in range(1, count+1) if links[j]["status"] in ("clear", "uncertain")]
    if len(candidates) != 1:
        return None, "multiple" if candidates else "no_match"
    j, = candidates
    return (j, "unique") if links[j]["status"] == "clear" else (None, "uncertain")


def analyze(row, record):
    i, im, a, req = row
    size = im["size"]
    ensure(i == record["i"] and im["sha"] == record["sha"] and req == REQUEST, "binding")
    boxes, info = regions(req, record["det"], size)
    poses = record["joints"]
    ensure(record["boxes"] == [list(b) for b in boxes] and
           np.shape(poses) == (len(boxes), 133, 3) and np.isfinite(poses).all(), "pose layout")
    links = [link(a, b, size) for b in poses]
    selectors = {k: choose(k, "", req, boxes, info) for k in ("frame", "largest", "central")}
    selectors["track"] = unique(links, info["people"])
    original = STATES[state_of(a, size)]
    choices, anonymous = {}, {}
    for key, (j, why) in selectors.items():
        entry = dict(index=j, reason=why, state="unresolved", recovery=False, preserved=False)
        anonymous[key] = []
        if j is not None:
            b = poses[j]
            state = STATES[state_of(b, size)]
            points, left = pair(b, *size)
            keep = retained(a, b, size)
            ok = links[j]["status"] == "clear" and keep == "retained" and state == "pair"
            entry.update(state=state, left_index=left, linkage=links[j]["status"], retention=keep,
                         recovery=ok and original in ("left", "right"),
                         preserved=ok and original == "pair")
            anonymous[key] = points
        choices[key] = entry
    return anonymous, dict(info, original=original, links=links, choices=choices,
                           subject_verified=False, fallback="H")


def summary(details):
    counts = defaultdict(Counter)
    for d in details:
        ensure(d["subject_verified"] is False and d["fallback"] == "H", "identity")
        for group in ("all", d["original"]):
            c = counts[group]
            c["n"] += 1
            c["multi"] += int(d["people"] > 1)
            c["poses"] += len(d["links"])
            for k, v in d["choices"].items():
                for name in ("reason", "state", "linkage", "retention"):
                    c[k+"/"+name+"/"+v.get(name, "unresolved")] += 1
                for name in ("recovery", "preserved"):
                    c[k+"/"+name] += int(v[name])
    return dict(counts)
