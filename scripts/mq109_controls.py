"""Post-hoc hand-position controls for object selection only. No mask or answer input.

python -B scripts/mq109_controls.py build RUN MQ108 NEW
python -B scripts/mq109_controls.py score RUN MQ108 NEW PIN MQ106 MQ105 REPORT
The donor inventory uses video directories only and never inspects the pair list.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import PAIR
from mq107_detect import INPUT
from mq108_check import object_ok
from mq108_inputs import inputs
from mq109_select import NAMES, PLAN

DESIGN = PLAN.with_name("controls.md")
LOCK = "cc430d661fb6496dfe35770768e486c28468395c1705b4751ff520ef9b065cf5"


def rerank(boxes, scores, hands):
    if not boxes or not hands:
        return 0 if boxes else None
    h = np.array(hands).reshape(2, 2, 2)
    centers = h.mean(axis=1)
    edges = np.array(boxes).reshape((-1, 2, 2))
    nearest = np.clip(centers[None], edges[:, :1], edges[:, 1:])
    offsets = (centers[None]-nearest)/(h[:, 1]-h[:, 0])[None]
    costs = np.square(offsets).sum(axis=-1).min(axis=-1)
    return int(np.argmax(np.array(scores)/(1+costs)))


def reflect(hands):
    return [[1920-r, y, 1920-l, b] for l, y, r, b in hands]


def build(root, old, out):
    seal(root/"selection", LOCK)
    rows = load(root/"selection/choices.json")
    requests = inputs(old/"names", NAMES)
    videos = defaultdict(list)
    for i, (r, req) in enumerate(zip(rows, requests, strict=True)):
        require(r["sha"] == req["sha"], "image")
        if r["regions"]["local"]:
            videos[Path(req["file"]).parent].append(i)
    result = []
    for i, (r, req) in enumerate(zip(rows, requests, strict=True)):
        h = r["regions"]["local"]
        def pick(hands):
            return rerank(r["boxes"], r["scores"], hands)
        require(pick(h) == r["selected"]["P"], "reimplementation")
        donors = [j for j in videos[Path(req["file"]).parent] if j != i] if h and r["boxes"] else []
        counts = Counter(pick(rows[j]["regions"]["local"]) for j in donors)
        if not donors and r["boxes"]:
            counts[0] = 1
        result.append(dict(sha=r["sha"], reflected=pick(reflect(h)), donors=len(donors),
                           pooled=[counts[j] for j in range(len(r["boxes"]))]))
    out.mkdir()
    dump(out/"choices.json", result)
    dump(out/"seal.json", dict(plan=digest(DESIGN), code=digest(Path(__file__)),
              files={"choices.json": digest(out/"choices.json")}))
    print(out.resolve(), len(result), digest(out/"seal.json"))


def score(root, old, folder, pin, prior, pairing, out):
    meta = seal(folder, pin)
    require(meta["plan"] == digest(DESIGN) and meta["code"] == digest(Path(__file__)), "design")
    seal(root/"selection", LOCK)
    table = load(root/"selection/choices.json")
    control = load(folder/"choices.json")
    seal(prior/"visor", INPUT)
    refs = load(prior/"visor/join.json")
    photos = load(prior/"visor/prompts.json")
    requests = inputs(old/"names", NAMES)
    pairs = load(pairing/"contact/pairs.json", PAIR)
    by_id, donors = {}, []
    for row, alt, req, link, photo in zip(table, control, requests, refs, photos, strict=True):
        key = (link["i"], link["j"])
        require(row["sha"] == alt["sha"] == req["sha"] == photo["sha"], "photo")
        hits = [object_ok(b, photo["box"]) for b in row["boxes"]]
        weights = alt["pooled"]
        if row["regions"]["local"] and hits:
            donors.append(alt["donors"])
        def at(i):
            return int(i is not None and hits[i])
        by_id[key] = dict(F=at(row["selected"]["F"]), P=at(row["selected"]["P"]),
                          reflected=at(alt["reflected"]),
                          donor=sum(w for w, ok in zip(weights, hits, strict=True) if ok)/max(1, sum(weights)))
    names = ("F", "P", "reflected", "donor")
    q = {k: sum(row[k] for row in by_id.values()) for k in names}
    p = {k: sum(by_id.get(tuple(a), {}).get(k, 0)*by_id.get(tuple(b), {}).get(k, 0)
                for a, b in pairs) for k in names}
    require((q["F"], q["P"], p["F"], p["P"]) == (350, 389, 105, 122) and len(donors) == 665,
            "reference totals")
    data = dict(seal=pin, eligible=len(donors), no_donor=donors.count(0), donor_range=[min(donors), max(donors)],
                queries=q, pairs=p)
    dump(out, data)
    print(out.resolve(), data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("build", "score"))
    ap.add_argument("root", type=Path)
    ap.add_argument("old", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()
    if args.mode == "build":
        build(args.root, args.old, args.folder)
    else:
        score(args.root, args.old, args.folder, args.rest[0], *map(Path, args.rest[1:]))
