"""Replay frozen MQ125 frame actions by exact box, with no reference answers.

python -B scripts/mq125_returns.py SELECTED PIN MQ108 MQ109 NEW
The archived receiver checks every mask hash. T and capped C can query only
their scheduled image-box combinations. S is a separate full-cost control.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_read import contact
import mq106_capture as capture
from mq109_read import OLD, SAM
from mq109_select import MODES
import mq125_inputs as inputs

REFERENCE = "7cec649eaebb08c91b510028f92ebad565717a88d7d0ecb360fd0f9079707571"
ARMS = "BTCS"
SIZE = 270*480//8


def index(old, previous):
    plan = seal(previous/"selection", inputs.PIN)
    meta = load(previous/"blind/seal.json", REFERENCE)
    require(meta["selection"] == inputs.PIN and meta["sam"] == SAM, "archive")
    batches = [(old/"masks", OLD, old/"sam_raw", SAM)]
    for a, b in zip(plan["batches"], meta["stats"], strict=True):
        k = a["tag"]
        batches.append((previous/"selection"/k, plan["files"][k+"/seal.json"],
                        previous/"fresh_raw"/k, b["seal"]))
    lookup = {}
    repeat = 0
    for folder, pin, raw, stamp in batches:
        kind, requests = capture.prompts(folder, pin)
        receipt = seal(raw, stamp)
        require(kind == "visor" and receipt["inputs"] == pin and receipt["model"] == capture.PINS
                and receipt["code"] == digest(Path(capture.__file__)), "mask source")
        path = raw/"masks.bin"
        require(path.stat().st_size == SIZE*len(requests), "packed size")
        for n, (p, r) in enumerate(zip(requests, load(raw/"records.json"), strict=True)):
            require(p["sha"] == r["sha"], "record")
            key, item = (p["sha"], tuple(p["box"])), (path, n)
            if key in lookup:
                require(bits(lookup[key]) == bits(item), "control mismatch")
                repeat += 1
            else:
                lookup[key] = item
    require(repeat == 4 and len(lookup) == 992, "archive membership")
    return lookup


def bits(item):
    path, n = item
    with path.open("rb") as f:
        f.seek(SIZE*n)
        block = f.read(SIZE)
    require(len(block) == SIZE, "packed data")
    return block


def request(row, k, arm):
    rule = row["plans"][k]
    flag = {"B": False, "S": rule["rank"] is not None, "T": rule["ask"], "C": rule["cap"]}[arm]
    if not flag:
        return None
    require(rule["rank"] is not None and (arm != "C" or rule["ask"]), "unauthorized request")
    return row["sha"], tuple(row["boxes"][rule["rank"]])


def action(row, k, arm, read):
    key = request(row, k, arm)
    if key is None:
        return (0, row["plans"][k]["B"])
    mask = read(key)
    hands = row["regions"]["local"]
    return (1, contact(key[1], hands, mask)["votes"]["S"] if hands else 0)


def main(folder, pin, old, previous, out):
    import cv2
    cv2.setNumThreads(1)
    info = seal(folder, pin)
    require(info["code"] == digest(Path(inputs.__file__)) and info["protocol"] == digest(inputs.PLAN),
            "input lock")
    rows = load(folder/"routes.json")
    bank = index(old, previous)
    keys = [k+a for k in MODES for a in ARMS]
    output = [dict(sha=r["sha"], actions={}) for r in rows]
    used = {arm: set() for arm in ARMS}
    costs = Counter()
    for arm in ARMS:
        for k in MODES:
            # Verification and indexing are offline. Give each arm only its own sparse lookup.
            allowed = {q for r in rows if (q := request(r, k, arm)) is not None}
            remaining = {q: bank[q] for q in allowed}
            def read(key):
                data = bits(remaining.pop(key))
                return np.unpackbits(np.frombuffer(data, np.uint8)).reshape(270, 480)
            for r, z in zip(rows, output, strict=True):
                cost, vote = action(r, k, arm, read)
                z["actions"][k+arm] = [cost, int(vote)]
                costs[k+arm] += cost
            require(not remaining and costs[k+arm] == len(allowed), "unbilled mask")
            used[arm].update(allowed)
    require(used["S"] == set(bank), "unmatched capture")
    seal(previous/"blind", REFERENCE)
    archived = load(previous/"blind/votes.json")
    for r, a in zip(output, archived, strict=True):
        require(r["sha"] == a["sha"], "frame")
        for k in MODES:
            panel = a["panels"][k]
            require(r["actions"][k+"T"][0] == panel["ask"] and all(
                    r["actions"][k+j][1] == panel["votes"][j] for j in "BTS"), "vote mismatch")
    stats = dict(unique={k: len(v) for k, v in used.items()}, costs=dict(costs),
                 feasible=[k for k in keys if costs[k] <= inputs.LIMIT],
                 ts_disagreements={k: sum(r["actions"][k+"S"][1] != r["actions"][k+"T"][1] for r in output)
                          for k in MODES})
    out.mkdir()
    dump(out/"actions.json", output)
    dump(out/"budget.json", stats)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), reference=REFERENCE,
         files={k: digest(out/k) for k in ("actions.json", "budget.json")}))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "pin", "old", "previous", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
