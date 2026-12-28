"""Select conflicts without labels, using pinned automatic poses and boxes.

python -B scripts/mq119_select.py MQ57 MQ58 MQ59 MQ60 MQ87 MQ90 MQ118 NEW
Writes private row flags and an aggregate coverage summary.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump, read
from mq58_pose import inside, pair
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_detect import requests
from mq90_replay import candidates
from mq90_rules import vote
from mq106_inputs import POSE, DINO
from mq118_select import PANELS, QUOTA, archive, rank

PLAN = Path(__file__).resolve().parents[1]/"reports/mq119_conflict/protocol.md"
SELECTION = "6a5205ee637d32c8d45a5fb783085478861726ff2f57fd40afcc5f7d7339a90d"
VOTES = "04904ad38fbed316fa6ff04f64fb29ef5820c79dee59b33d1203e3c2a4694d58"
VALID = ("conflict", "agree")


def classify(side, size, wrists, boxes, top):
    if abs(side) != 1:
        return "other"
    if not all(inside(w, size) for w in wrists):
        return "outside"
    if pair(wrists) is None:
        return "same_x"
    if not boxes:
        return "no_box"
    if top is None:
        return "score_tie"
    pick = vote([w[:2] for w in wrists], boxes[top])
    return ("agree" if pick == side else "conflict") if pick else "distance_tie"


def select(rows, cap):
    pool = [r for r in rows if r["kind"] in VALID]
    conflict = [r for r in pool if r["kind"] == "conflict"]
    k = min(len(conflict), cap)
    masks = dict(review=rank(conflict, k), low=rank(pool, k), wide=rank(pool, len(conflict)))
    ordered = sorted(pool, key=lambda r: (r["confidence"], r["sha"]))
    tier = {r["sha"]: 3*i//len(pool) for i, r in enumerate(ordered)}
    for r in rows:
        r.update({m: r["sha"] in ids for m, ids in masks.items()}, tier=tier.get(r["sha"], -1))
    return dict(n=len(rows), single=sum(abs(r["state"]) == 1 for r in rows),
                eligible=len(pool), reasons=dict(Counter(r["kind"] for r in rows)),
                conflicts=len(conflict), conflict_nouns=len({r["name"] for r in conflict}),
                cap=cap, review=k, review_low=len(masks["review"] & masks["low"]),
                conflict_wide=len(rank(conflict, len(conflict)) & masks["wide"]))


def main(first, original, weak, transfer, crossed, root, last, out):
    seal(last/"selected", SELECTION)
    rows, coverage = archive(first, original, weak, transfer, crossed, root)
    require(rows == load(last/"selected/rows.json") and
            coverage == load(last/"selected/coverage.json"), "input reconstruction")
    pin = seal(root/"replay", DINO)["capture"]
    capture = Path((root/"capture.path").read_text().strip())/"data"
    seal(capture, pin)
    joints = [j for d, code in zip((first, transfer, crossed), POSE, strict=True)
              for j in load(d/"pose/joints.json", code)]
    records = zip(rows, joints, requests(root/"requests.json"), read(capture/"raw.jsonl"),
                  load(root/"replay/decisions.json"), strict=True)
    for r, pose, req, raw, old in records:
        require(all(r["sha"] == v["sha"] for v in (pose, req, raw, old))
                and r["state"] == old["state"] and r["i"] == pose["i"], "identity")
        boxes, rejected, top = candidates(raw["raw"], req["name"], req["size"])
        require(list(map(list, boxes)) == raw["boxes"] == old["boxes"] and top == old["top"]
                and rejected == raw["rejected"], "detector replay")
        wrists = pose["joints"][9:11]
        r.update(kind=classify(r["state"], r["size"], wrists, boxes, top), wrists=wrists,
                 top=top, boxes=boxes)
    info = {p: select([r for r in rows if r["panel"] == p], QUOTA[p]) for p in PANELS}
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"coverage.json", info)
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)), inputs=SELECTION,
                               detector=DINO, capture=pin, poses=POSE,
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(info, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "first original weak transfer crossed root last out".split():
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
