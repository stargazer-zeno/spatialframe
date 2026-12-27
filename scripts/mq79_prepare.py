"""Bind MQ79 MirrorQA training frames and export an image-only request list.

python -B scripts/mq79_prepare.py BASE LOWER MQ65 MQ69 MQ72 NEW
No target labels. Keep task text, order and positions out of model requests.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from mq8_data import checked, digest, dump
from mq30_data import plan, components
from mq31_chains import extract, select
from mq33_inputs import image
from mq61_score import array
from mq66_predict import CAP
from mq69_data import LOWER
from mq77_inputs import load, seal
from mq77_policy import require
from mq78_overlap import OBS, PRE
from mq78_predict import MQ69

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq79_axis/protocol.md"


def parse(question):
    """1 is a heading request, 2 is travel, 0 is unresolved."""
    text = " ".join(question.lower().split())
    def has(pattern):
        return bool(re.search(r"\b(?:"+pattern+r")\b", text))
    if has("leftmost|rightmost|middle"):
        return 0, 0, "subject"
    if has("about to|preparing to|going to"):
        return 0, 0, "future"
    polarity = int(has("front|forward[s]?|ahead"))-int(has("behind|back|backward[s]?"))
    if not polarity:
        return 0, 0, "mixed"
    if has("board|surfboard|skateboard"):
        return 2, polarity, "board"
    if has("step(ping|ped|s)?"):
        return 2, polarity, "step"
    if has("him|her|himself|herself|body|extend(ed|ing)?|kick(ing|s)?"):
        return 1, polarity, "person"
    return 0, 0, "other"


def heading(pts, size):
    nose, a, b = (pts[j] for j in (0, 3, 4))
    if any(not (0 <= x < size[0] and 0 <= y < size[1] and s >= .5)
           for x, y, s in (nose, a, b)):
        return 0
    return int(np.sign(nose[0] - (a[0]+b[0])/2))


def run(base, lower, recovery, agent, programs, out):
    seal(programs/"observe", OBS)
    seal(programs/"predictions", PRE)
    seal(recovery/"data", LOWER)
    seal(agent/"data", MQ69)
    require(digest(lower/"seal.json") == CAP, "pose archive")
    data = array(programs/"observe/bank.npz")
    code = array(programs/"predictions/programs.npz")["code"]
    meta = array(agent/"data/meta.npz")
    ids = meta["ids"]
    public, idx, folds, parts = plan(base)
    np.testing.assert_array_equal(data["part"], parts[ids])
    np.testing.assert_array_equal(data["group"], components(public, idx)[ids])
    np.testing.assert_array_equal(data["text"], [public[i]["question"] for i in ids])
    np.testing.assert_array_equal(array(recovery/"data/common.npz")["ids"], ids[240:])
    norm = [" ".join(q.lower().split()) for q in data["text"]]
    match = code == "depth"
    counts = Counter(q for q, ok in zip(norm, match) if ok)
    require(len(ids) == len(set(ids)) == 609 and match.sum() == 154 and
            len(counts) == 112 and sorted(counts.values())[-2:] == [12, 15], "panel")
    entries, private = [], []
    raw, diag = [checked(lower, name+".jsonl", "seal.json") for name in ("raw", "diagnostics")]
    for i, (frame, info) in enumerate(zip(raw, diag, strict=True), 240):
        if not match[i]:
            continue
        row = public[ids[i]]
        part = data["part"][i]
        require(frame["sha"] == row["sha"] and info["selection"]["frame"]["index"] == 0
                and part in ("foot", "leg") and not info["subject_verified"], "scene")
        pts, size = frame["joints"][0], frame["boxes"][0][2:]
        pair = select(extract(pts, size, "coco133"), size, part, "middle")
        if pair is None:
            require(not data["h"][i], "missing pose")
            continue
        screen = sorted(pair[0])
        h = 1-2*int(pair[0][0] != screen[0])
        require(h == data["h"][i] and screen[0][0] < screen[1][0], "identity")
        req = dict(name=row["name"], sha=row["sha"], size=size)
        image(req)
        entries.append(req)
        axis, sign, category = parse(norm[i])
        private.append(dict(i=i, centers=screen, people=info["people"], head=heading(pts, size),
                            axis=axis, sign=sign, category=category))
    require(len(entries) == len({x["sha"] for x in entries}) == 91, "conditional rows")
    out.mkdir()
    dump(out/"images.json", entries)
    dump(out/"pair.json", private)
    np.savez(out/"meta.npz", depth=match, part=data["part"], group=data["group"],
             h=data["h"], frequent=np.array([counts[q] >= 12 for q in norm]) & match)
    scope = dict(n=len(entries), people_one=sum(row["people"] == 1 for row in private),
                 labels=dict(Counter(row["category"] for row in private)))
    dump(out/"seal.json", dict(protocol=digest(PROTOCOL), code=digest(Path(__file__)),
         files={p.name: digest(p) for p in out.iterdir()}, scope=scope))
    print(scope, digest(out/"images.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "lower", "recovery", "agent", "programs", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
