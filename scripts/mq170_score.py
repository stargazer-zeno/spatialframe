"""MQ170 one-pass scoring on 64 historical training references only.

python -B scripts/mq170_score.py RUNS BLIND PIN NEW_FOLDER
Write a private error mask and public aggregate effects. Direct QA replay is gated.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import DATA, digest, dump
from mq30_data import plan, decode
from mq77_inputs import load
from mq77_policy import require
from mq138_lock import FIELDS
from mq150_data import run, same
from mq170_lock import REPORTS, frozen_lists
from mq170_stats import evaluate

SUMMARY = "ff5ac5c53db6d702f3dc79406c198e3b4079c86557443e45d2f59fa3f8b45f25"


def replay(x, flags, y, error, base):
    out = {}
    for name, mask in flags.items():
        chosen = x["direct"][mask]
        hit = chosen == y[mask, None]
        fix = (hit & error[mask, None]).sum(0)
        harm = (~hit & ~error[mask, None]).sum(0)
        delta = fix-harm
        cost = x["base"]+x["fees"][mask].sum(0)
        require(cost[0] == 594 and (cost[6:] == x["base"][6:]).all(), "retained charges")
        out[name] = dict(repairs=fix.tolist(), harms=harm.tolist(), net=delta.tolist(),
                         abstain=(chosen == 0).sum(0).tolist(), correct609=(base+delta).tolist(),
                         cost=dict(zip(FIELDS, cost.tolist())))
    return out


def score(root, blind, pin, out):
    x, flags = frozen_lists(blind, pin)
    old = load(REPORTS/"mq167_semantic/summary.json", SUMMARY)
    base = np.asarray(old["total"]["counts"]["Full"])
    same(base, [483, 488, 476])
    public, idx, _, _ = plan(run(root, "16_body"))
    same([public[i]["sha"] for i in x["ids"]], x["sha"])
    keys = [idx[i]["id"] for i in x["ids"]]
    require(len(set(keys)) == len(keys) == 64, "whitelist")
    path = DATA/"train_gold.jsonl"
    ref = load(DATA/"manifest.json")["outputs"][path.name]
    require(digest(path) == ref, "training archive")
    out.mkdir()
    with path.open("rb") as stream:
        gold = decode(stream, set(keys))
    y = np.array([gold[k] for k in keys])
    error = x["vote"] != y
    np.save(out/"error.npy", error, allow_pickle=False)
    require(sum(~error) == old["sections"]["depth"]["fixed"]["full"] == 51, "roster checksum")
    result = evaluate(x, flags, error)
    if result["gate"]:
        result["direct"] = replay(x, flags, y, error, base)
    dump(out/"results.json", result)
    dump(out/"seal.json", dict(blind=pin, labels=ref, aggregate=SUMMARY,
         files={k:digest(out/k) for k in ("error.npy", "results.json")}))
    print("original", int((~error).sum()), "of 64, inspections",
          {k:v["found"] for k,v in result["sections"]["all"]["rows"].items()})
    print("direct gate", result["gate"], "seal", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("blind", type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.root, a.blind, a.pin, a.out)
