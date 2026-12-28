"""Recount full and conditionally executed MQ108 from post-seal coordinates.

python -B scripts/mq108_check.py RUN LIVE_PIN MQ106 MQ107 MQ88 MQ105 NEW_JSON
Compare bitmaps and slots without any correction to the sealed predictions.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import PAIR, REGISTRY
from mq107_detect import INPUT
from mq107_check import choice, hit

PRIOR = "08ce5bf543afbc831240cf476e9312cc5c2678803e7cf503f1cdc65642595cb4"


def object_ok(d, gt):
    if d is None:
        return False
    a, b = np.array(d).reshape(2, 2), np.array(gt).reshape(2, 2)
    area = sum(np.prod(v[1]-v[0]) for v in (a, b))
    inside = np.maximum(0, np.minimum(a[1], b[1])-np.maximum(a[0], b[0])).prod()
    return bool(3*inside >= area)


def packed(path):
    result = {}
    with (path/"masks.bin").open("rb") as f:
        for r in load(path/"records.json"):
            b = f.read(16200)
            require(r["grid"] == [270, 480] and len(b) == 16200 and r["sha"] not in result, "pack")
            result[r["sha"]] = b
        require(not f.read(1), "remainder")
    return result


def audit(run, pin, prior, old, registry, pairing, out):
    import cv2
    cv2.setNumThreads(1)
    base, route = [load(run/f) for f in ("results.json", "routing.json")]
    require(route["source"] == digest(run/"results.json"), "score link")
    full = seal(run/"blind", base["seal"])
    live = seal(run/"live", pin)
    seal(run/"dynamic_raw", live["raw"])
    seal(run/"sam_raw", full["inputs"]["sam"])
    seal(prior/"visor", INPUT)
    seal(old/"support", PRIOR)
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = load(pairing/"contact/pairs.json", PAIR)
    masks, dynamic = packed(run/"sam_raw"), packed(run/"dynamic_raw")
    tables = [load(path) for path in (run/"blind/votes.json", run/"live/votes.json",
              prior/"visor/prompts.json", prior/"visor/join.json", old/"support/votes.json")]
    require(len(dynamic) == route["calls"] == live["stats"]["images"], "requests")
    costs, selected = {}, set()
    matches, changes, different = 0, 0, 0
    for auto, actual, ref, h, prev in zip(*tables, strict=True):
        i, j = q = h["i"], h["j"]
        y = rows[i]["gold"][j]
        key = auto["sha"]
        require(key == actual["sha"] == ref["sha"] == prev["sha"] and auto["target"] == actual["target"],
                "photo order")
        combined = auto["regions"]["same"]
        local = auto["regions"]["local"]
        require(combined == prev["panels"]["A"]["hands"] and local == prev["panels"]["H"]["hands"],
                "drift in original hand-arm linkage")
        right_obj = object_ok(auto["target"], ref["box"])
        matches += int(right_obj)
        call = actual["ask"]
        if call:
            require(masks[key] == dynamic[key], "conditional mask drift")
            selected.add(key)
        require(call == auto["route"]["ask"], "call drift")
        require(bool(auto["target"]) == (key in masks), "mask coverage")
        votes = auto["obs"]["local"]["votes"]
        expected = votes["S" if call else "B"]
        require(actual["slot"] == expected and actual["hand"] ==
                (combined[int(expected == 1)] if expected else None), "selected prediction")
        result = dict(ask=bool(right_obj and actual["hand"] and hit(actual["hand"], h["hands"], y)))
        different += int(expected != votes["S"])
        changes += int(votes["B"] != votes["S"])
        for mode in ("local", "same"):
            slot = auto["obs"][mode]["votes"]["S"]
            if auto["target"] and combined:
                mask = np.unpackbits(np.frombuffer(masks[key], np.uint8)).reshape(270, 480)
                if mask.any():
                    _, independent = choice(auto["target"], auto["regions"][mode], mask)
                    require(independent["S"] == slot, "distance transform")
            winner = combined[int(slot == 1)] if slot else None
            result[mode] = bool(right_obj and winner and hit(winner, h["hands"], y))
        costs[q] = result
    require(selected == set(dynamic) and len(costs) == 764 and
            matches == base["coverage"]["objects"]["correct"], "inventory")
    totals = {}
    for name in ("ask", "local", "same"):
        count = sum(all(costs.get(tuple(q), {}).get(name, False) for q in g) for g in pairs)
        single = sum(v[name] for v in costs.values())
        expected = route["metrics"]["S"] if name == "ask" else base["metrics"]["joint"]
        arm = "ask" if name == "ask" else name+"_S"
        require(expected["pairs"]["hits"][arm] == count and expected["queries"]["hits"][arm] == single,
                "recount")
        totals[name] = dict(pairs=count, queries=single)
    summary = dict(seal=pin, capture=live["stats"], source=digest(run/"routing.json"),
                   same_masks=len(selected), detected=len(masks), matches=matches, totals=totals,
                   changed_slots=changes, differing_from_full=different)
    dump(out, summary)
    print(out.resolve(), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("paths", nargs=5, type=Path)
    a = parser.parse_args()
    audit(a.root, a.pin, *a.paths)
