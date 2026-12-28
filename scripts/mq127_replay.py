"""Lock MQ127 outputs using only PT's paid image-box keys and fixed hand slots.

python -B scripts/mq127_replay.py SELECTED PIN MQ108 MQ109 MQ126 NEW
Outputs private frame rectangles plus an aggregate budget, without references.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq125_returns import index, bits
import mq127_routes as routes

OUTPUTS = "2900cb08ccce264cc2330b04be564d7cadcf6f39a3b5ebbf230701e1d50f96b4"
KEYS = ("PT", "W5", "M", "Q", "F")


def extent(mask):
    """Return full-cell edges in source pixels, half open, over all components."""
    require(mask.shape == (270, 480), "grid")
    y, x = np.nonzero(mask)
    if not len(y):
        return None
    return [4*int(x.min()), 4*int(y.min()), 4*(int(x.max())+1), 4*(int(y.max())+1)]


def prediction(r, w5, reader):
    original = r["PT"]
    tight = extent(reader((r["sha"], tuple(original)))) if r["ask"] else None
    boxes = dict(PT=original, W5=w5, M=tight or original, Q=r["Q"] if tight else original, F=r["F"])
    for box in boxes.values():
        require(box is None and original is None or (box is not None and original is not None and
                0 <= box[0] < box[2] <= 1920 and 0 <= box[1] < box[3] <= 1080), "coordinate limits")
    return boxes, tight is not None


def main(folder, pin, old, source, previous, out):
    lock = seal(folder, pin)
    require(lock["protocol"] == digest(routes.PLAN) and lock["code"] == digest(Path(routes.__file__)), "routes")
    seal(previous/"selected", routes.ROUTES)
    require(seal(previous/"blind", OUTPUTS)["selected"] == routes.ROUTES, "old outputs")
    rows = load(folder/"routes.json")
    priors = load(previous/"selected/routes.json")
    archived = load(previous/"blind/outputs.json")
    bank = index(old, source)
    pending = {(r["sha"], tuple(r["PT"])) for r in rows if r["ask"]}
    allowed = {key: bank[key] for key in pending}
    records = {path: load(path.parent/"records.json") for path in {p for p, _ in allowed.values()}}

    def read(key):
        path, n = allowed.pop(key)
        d = records[path][n]
        require(d["sha"] == key[0] and d["size"] == list(routes.SIZE) and d["grid"] == [270, 480], "receipt")
        mask = np.unpackbits(np.frombuffer(bits((path, n)), np.uint8)).reshape(270, 480)
        require(int(mask.sum()) == d["area"], "foreground count")
        return mask

    outputs, changes, paid_changes = [], Counter(), Counter()
    nonempty = 0
    for r, p, a in zip(rows, priors, archived, strict=True):
        i, slot, cost = a["PT"]
        j, w_slot, w_cost = a["W5"]
        require(r["sha"] == p["sha"] == a["sha"] and r["rank"] == i and cost == r["ask"] and
                r["PT"] == (None if i is None else p["boxes"][i]) and slot == w_slot and cost == w_cost, "PT")
        boxes, ok = prediction(r, p["boxes"][j] if j is not None else None, read)
        nonempty += int(ok)
        for k, b in boxes.items():
            changes[k] += int(b != r["PT"])
            paid_changes[k] += int(cost and b != r["PT"])
        outputs.append(dict(sha=r["sha"], boxes=boxes, slot=slot, cost=cost))
    require(not allowed and len(pending) == sum(o["cost"] for o in outputs) == 320, "charges")
    report = dict(calls=len(pending), nonempty=nonempty, changes=dict(changes), paid_changes=dict(paid_changes))
    out.mkdir()
    dump(out/"outputs.json", outputs)
    dump(out/"budget.json", report)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), base=OUTPUTS,
         files={k: digest(out/k) for k in ("outputs.json", "budget.json")}))
    print(report, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "pin", "old", "source", "previous", "out"):
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
