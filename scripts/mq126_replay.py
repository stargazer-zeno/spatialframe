"""Replay the two sealed MQ126 call lists and same-slot box alternatives.

python -B scripts/mq126_replay.py SELECTED PIN MQ108 MQ109 NEW
Returns use only the requested exact image and box. No answers are opened.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq125_returns import index, action, request, bits
import mq126_routes as routes


def receive(rows, key, bank):
    allowed = {q for r in rows if (q := request(r, key, "C")) is not None}
    pending = {q: bank[q] for q in allowed}

    def read(q):
        block = bits(pending.pop(q))
        return np.unpackbits(np.frombuffer(block, np.uint8)).reshape(270, 480)

    outputs = []
    for r in rows:
        cost, slot = action(r, key, "C", read)
        outputs.append((r["plans"][key]["rank"], int(slot), cost))
    require(not pending and sum(a[2] for a in outputs) == len(allowed) <= routes.LIMIT, "fees")
    return outputs


def alternative(row, paid, key):
    """The PT observation is billed even if a new box and its B vote replace it."""
    p, slot, cost = paid
    require(key in ("K", "W5", "W"), "unknown route")
    if not slot or p is None:
        return paid
    votes = row["B"]
    if key == "K":
        j = row["plans"]["U"]["rank"]
        return (j, votes[j], cost) if j != p and votes[j] == slot else paid
    scores = row["support"]
    candidates = row["selected"] if key == "W5" else range(len(votes))
    best = p
    for j in candidates:
        if votes[j] == slot and scores[j] > scores[best]:
            best = j
    return paid if best == p else (best, votes[best], cost)


def metrics(rows, actions, key):
    diff = changes = outside = paid = unused = 0
    for r, a in zip(rows, actions, strict=True):
        i, s, c = a[key]
        p, slot, cost = a["PT"]
        diff += int(i != p)
        changes += int(s != slot)
        outside += int(i is not None and i not in r["selected"])
        paid += c
        if key not in routes.BASE:
            require(slot == s and c == cost and (p == i or r["B"][i] == s), "slot, cost or vote changed")
            unused += c*int(p != i)
    require(paid <= routes.LIMIT, "budget")
    return dict(changes=diff, changed_slots=changes, outside=outside, cost=paid, superseded=unused)


def main(folder, pin, old, previous, out):
    import cv2
    cv2.setNumThreads(1)
    meta = seal(folder, pin)
    require(meta["protocol"] == digest(routes.PLAN) and meta["code"] == digest(Path(routes.__file__)), "lock")
    rows = load(folder/"routes.json")
    bank = index(old, previous)
    require(set(bank) == {(r["sha"], tuple(r["boxes"][j])) for r in rows for j in r["selected"]}, "keys")
    base = {k: receive(rows, k, bank) for k in routes.BASE}
    outputs = []
    for i, r in enumerate(rows):
        pt = base["PT"][i]
        result = {k: base[k][i] if k in routes.BASE else alternative(r, pt, k) for k in routes.MODES}
        outputs.append(dict(result, sha=r["sha"]))
    report = {k: metrics(rows, outputs, k) for k in routes.MODES}
    out.mkdir()
    dump(out/"outputs.json", outputs)
    dump(out/"budget.json", report)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("outputs.json", "budget.json")}))
    print(report, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "pin", "old", "previous", "out"):
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
