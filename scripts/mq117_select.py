"""Rebuild MQ33 single-limb geometry, freeze MQ117 choices without answers.

python -B scripts/mq117_select.py MQ31_RUN MQ32_RUN MQ33 MQ116 NEW
Outputs private per-question masks and one aggregate coverage file.
"""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq33_capture import replay
from mq33_inputs import rows
from mq39_track import link, unique
from mq66_predict import strength
from mq77_inputs import seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq115_track import centers, candidate

PLAN = Path(__file__).resolve().parents[1]/"reports/mq117_review/protocol.md"
VIEWS = "206cbb2ff17e45539599141b6a7264ea853c689407789842d6d89bff8d87728a"
OLD = "31f6a650fe9e7aa10a5a87c0b54aa5e82c0b52f5ed785da52036c3280e2c0b14"
PARTS = ("foot", "leg")
STATES = ("conflict", "lost", "unlinked", "stable")
QUOTA = {"foot": 6, "leg": 7}


def continuity(reference, side, pair, size):
    """Return status and normalized displacement if stable. Missing is not a reversal."""
    if pair is None:
        return "unlinked", 0.
    distances = [math.inf if x is None else math.dist(reference, x)/math.hypot(*size) for x in pair]
    own, other = distances[side], distances[1-side]
    if other <= .05 and other < own:
        return "conflict", 0.
    if own <= .05 and own < other:
        return "stable", own
    return "lost", 0.


def tiebreak(i):
    return sha256(("MQ117/17/"+str(int(i))).encode()).hexdigest()


def select(d, metric):
    """Only the geometry table is available to this selector."""
    chosen = np.zeros(len(d["ids"]), bool)
    boundary = np.zeros_like(chosen)
    for p in PARTS:
        pool = np.flatnonzero((d["part"] == p) & (d["side"] != 0))
        count = QUOTA[p]
        require(len(pool) >= count, "quota")
        def key(i):
            if metric == "confidence":
                return (d["confidence"][i],)
            require(metric == "continuity", "unknown rule")
            return STATES.index(d["state"][i]), -d["distance"][i]
        order = sorted(pool, key=lambda i: (key(i), tiebreak(d["ids"][i])))
        chosen[order[:count]] = True
        cut = [i for i in order if key(i) == key(order[count-1])]
        if not all(chosen[cut]):
            boundary[cut] = True
    return chosen, boundary


def describe(d, mask):
    def tally(name):
        return dict(sorted(Counter(d[name][mask].tolist()).items()))
    q, tracked = d["qbox"][mask], d["track"][mask]
    return dict(n=int(sum(mask)), groups=len(set(d["group"][mask])), state=tally("state"),
                link=tally("reason"), question_box=int(sum(q > 0)), unique=int(sum(tracked > 0)),
                same_box=int(sum((q > 0) & (q == tracked))), boundary=int(sum(d["tie"][mask])),
                selected={a: int(sum(d[a][mask])) for a in "ACB"})


def build(first, second, lower, last):
    seal(lower/"data", SOURCES["lower"])
    replay(first, second, lower/"data")
    seal(last/"views", VIEWS)
    with np.load(last/"views/history.npz", allow_pickle=False) as archive:
        d = {k: archive[k] for k in ("ids", "group", "part", "side", "question", "gap")}
    items = rows(first, second, "full")
    raw, diag = [read(lower/"data"/(s+".jsonl")) for s in ("raw", "diagnostics")]
    results = []
    for (i, im, act, _), r, meta in zip(items, raw, diag, strict=True):
        size, part, poses = im["size"], act["part"], r["joints"]
        require(im["index"] == d["ids"][i] and r["i"] == i and im["sha"] == r["sha"]
                and d["part"][i] == part and r["boxes"][0] == [0, 0, *size]
                and meta["subject_verified"] is False, "cohort")
        before = centers(poses[0], size, part)
        v = int(bool(before[1]))-int(bool(before[0]))
        require(v == d["side"][i], "anatomical side")
        q = meta["selection"]["question"]["index"]
        _, order = candidate(poses, q, size, part)
        require(bool(order and d["gap"][i]) == d["question"][i], "question recovery")
        if not v:
            results.append(("off", "off", 0., 0., 0, 0))
            continue
        side = int(v > 0)
        confidence = strength(poses[0], size, part)
        require(confidence[side] >= .5 > confidence[1-side], "chain confidence")
        j, why = unique([None]+[link(poses[0], x, size) for x in poses[1:]], meta["people"])
        after = centers(poses[j], size, part) if j is not None else None
        state, offset = continuity(before[side], side, after, size)
        results.append((state, why, offset, confidence[side], q or 0, j or 0))
    names = ("state", "reason", "distance", "confidence", "qbox", "track")
    for name, values in zip(names, zip(*results), strict=True):
        d[name] = np.array(values)
    d["A"], d["tie"] = select(d, "continuity")
    d["C"], _ = select(d, "confidence")
    d["B"] = d["question"] & (d["side"] != 0)
    return d


def main(first, second, lower, last, out):
    d = build(first, second, lower, last)
    pool = d["side"] != 0
    require((len(pool), len(set(d["group"])), sum(pool)) == (369, 285, 44), "base")
    meta = dict(pool=describe(d, pool), selected={a: describe(d, d[a]) for a in "ACB"})
    for p, n in (("foot", 24), ("leg", 20)):
        mask = pool & (d["part"] == p)
        meta[p] = describe(d, mask)
        require(sum(mask) == n and all(sum(d[a] & mask) == QUOTA[p] for a in "ACB"), "part quota")
    meta["overlap"] = {a+b: int(sum(d[a] & d[b])) for a, b in ("AC", "AB", "CB")}
    out.mkdir()
    np.savez(out/"routes.npz", **d)
    dump(out/"coverage.json", meta)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PLAN), views=VIEWS,
                               lower=SOURCES["lower"], files={p.name: digest(p) for p in out.iterdir()}))
    print(meta["pool"], meta["overlap"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    main(*cli.parse_args().paths)
