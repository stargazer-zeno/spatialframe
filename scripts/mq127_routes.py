"""Lock MQ127 PT requests and detection-coordinate controls without any labels.

python -B scripts/mq127_routes.py MQ108 MQ126 NEW
Use raw same-noun proposals and pre-mask MQ126 routes. No SAM return or old score.
"""
import argparse
from collections import Counter
from math import ceil, floor, fsum
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq108_inputs import detections
from mq109_select import NAMES, OBJECTS

PLAN = Path(__file__).resolve().parents[1]/"reports/mq127_refine/protocol.md"
ROUTES = "70e4fed17ce6f8a6917771582b02908d3e9e3141a815ee6e44d715d964f07f6d"
SIZE = (1920, 1080)


def clusters(raw, noun):
    """Assign each suppressed box to the first suppressing seed, not the nearest seed."""
    pool = []
    for d in raw:
        if d["score"] <= .25 or d["label"].strip().lower() != noun.replace("_", " "):
            continue
        b = [min(max(0., x), v) for x, v in zip(d["box"], SIZE*2, strict=True)]
        if b[2] > b[0] and b[3] > b[1]:
            pool.append((-d["score"], b))
    groups = []
    ambiguous = 0
    for neg, b in sorted(pool):
        matches = [g for g in groups if iou(g[0][1], b) >= .7]
        if not matches:
            groups.append([(-neg, b)])
        else:
            matches[0].append((-neg, b))
            ambiguous += int(len(matches) > 1)
    return groups, ambiguous


def fuse(members):
    require(bool(members), "empty cluster")
    if len(members) == 1 or all(b == members[0][1] for _, b in members):
        return members[0][1]
    w = fsum(c for c, _ in members)
    return [fsum(c*b[j] for c, b in members)/w for j in range(4)]


def quantize(box):
    return [4*op(x/4) for op, x in zip((floor, floor, ceil, ceil), box, strict=True)]


def main(old, previous, out):
    names, raw, _ = detections(old/"names", NAMES, old/"objects2_raw", OBJECTS)
    seal(previous/"selected", ROUTES)
    routes = load(previous/"selected/routes.json")
    rows = []
    counts = Counter()
    for n, d, r in zip(names, raw, routes, strict=True):
        require(n["sha"] == r["sha"] == d["sha"], "binding")
        groups, ambiguous = clusters(d["raw"], n["noun"])
        require([g[0][1] for g in groups] == d["boxes"] == r["boxes"], "NMS")
        p = r["plans"]["PT"]
        rank = p["rank"]
        ask = p["cap"]
        require(p["ask"] == ask and bool(groups) == (rank is not None), "request drift")
        members = groups[rank] if rank is not None else []
        box = members[0][1] if members else None
        require(not ask or box, "missing prompt")
        fused = fuse(members) if members else None
        rows.append(dict(sha=r["sha"], rank=rank, ask=ask, PT=box, F=fused,
                         Q=quantize(box) if ask else box, members=len(members)))
        counts.update(dict(frames=1, raw_valid=sum(map(len, groups)), kept=len(groups),
                           ambiguous=ambiguous, with_box=int(bool(box)), asked=int(ask),
                           multi=int(len(members) > 1), multi_paid=int(ask and len(members) > 1),
                           fused_changes=int(fused != box)))
    require((len(rows), counts["kept"], counts["asked"]) == (764, 1710, 320), "scope")
    out.mkdir()
    dump(out/"routes.json", rows)
    dump(out/"coverage.json", dict(counts))
    dump(out/"seal.json", dict(prior=ROUTES, raw=OBJECTS, names=NAMES, code=digest(Path(__file__)),
         protocol=digest(PLAN), files={k: digest(out/k) for k in ("routes.json", "coverage.json")}))
    print(dict(counts), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    main(*cli.parse_args().paths)
