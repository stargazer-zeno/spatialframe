"""Recreate MQ91 predictor inputs and freeze answers before any training-label read.

python -B scripts/mq91_decode.py INPUTS PILOT CAPTURE CAPTURE_PIN NEW
Produces private decisions, token counts and an aggregate inference ledger.
"""
from collections import Counter
from pathlib import Path
import argparse
import math

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import seal
from mq77_policy import require, sign
from mq91_capture import PLAN, INPUTS, design, code
from mq91_views import layout, sample, specifications_for


def margins(values, direct):
    z = np.asarray(values, dtype=np.float64)
    require(z.shape == (2, 10) and np.isfinite(z).all(), "logit shape")
    if direct:
        delta = z[:, 1]-z[:, 0]
    else:
        delta = np.logaddexp(z[:, 8], z[:, 9])-np.logaddexp(z[:, 6], z[:, 7])
    return delta*np.array([1., -1.])


def decisions(r, raw):
    jobs = specifications_for(r)
    keys = [k for k, _, _ in jobs]
    require(keys == raw["keys"] and r["i"] == raw["i"] and len(keys) == len(raw["tokens"]) ==
            len(raw["logits"]), "input alignment")
    n = math.prod(layout(r["photo"]["size"]))
    require(raw["tiles"] == n+int(n > 1) and min(raw["tokens"]) > raw["tiles"]*256
            and raw["views"] == len(set(j for _, j, _ in jobs)), "rendering")
    pred, costs, strength, votes = {}, {}, {}, {}
    for i in range(0, len(keys), 2):
        k = keys[i]
        require(k == keys[i+1] and k not in pred, "swap pair")
        d = margins(raw["logits"][i:i+2], k == "D")
        factor = 1 if k == "D" else r["h"]
        strength[k] = (d*factor).tolist()
        votes[k] = sign(d*factor).tolist()
        pred[k] = int(sign(np.array(d.mean()*factor)))
        costs[k] = raw["tokens"][i:i+2]
    if not r["xy"]:
        require(list(pred) == ["D"], "unmarked fallback")
        pred.update(LQ=pred["D"], EQ=pred["D"], NQ=pred["D"])
    pred["fixed"] = -r["h"]*pred["LQ"] if r["xy"] else pred["D"]
    return dict(i=r["i"], pred=pred, votes=votes, strength=strength, costs=costs)


def verify(raw, pilot):
    err = []
    for v in pilot:
        w = raw[v["j"]]
        require(all(v[k] == w[k] for k in ("j", "i", "keys", "tokens", "tiles", "views", "calls", "padded")),
                "pilot orders")
        err.append(float(np.max(np.abs(np.subtract(v["logits"], w["logits"])))))
    require(len(err) and max(err) <= .25, "drift")
    return max(err)


def run(inputs, pilot, capture, pin, out):
    rows = design(inputs)
    cap = seal(capture, pin)
    smoke = seal(pilot, cap["pilot"])
    for meta, mode in [(cap, "train"), (smoke, "smoke")]:
        require(meta["mode"] == mode and meta["code"] == code() and meta["inputs"] == INPUTS
                and meta["plan"] == PLAN, "protocol")
    raw = read(capture/"raw.jsonl")
    small = read(pilot/"raw.jsonl")
    require([r["j"] for r in raw] == list(range(len(rows))) and [r["j"] for r in small] == sample(rows),
            "panel order")
    metrics = cap["metrics"]
    drift = verify(raw, small)
    require(drift == metrics["pilot_max"] and sum(len(k["keys"]) for k in raw) == metrics["inputs"] == 8616
            and sum(sum(v["tokens"]) for v in raw) == metrics["tokens"]
            and sum(v["views"]*v["tiles"] for v in raw) == metrics["tiles"]
            and sum(v["calls"] for v in raw) == metrics["batches"], "costs")
    answers = [decisions(r, v) for r, v in zip(rows, raw, strict=True)]
    counts = {}
    for d, v in zip(answers, raw, strict=True):
        for k, pair in d["costs"].items():
            b = counts.setdefault(k, Counter())
            b.update(inputs=2, tokens=sum(pair), visual=512*v["tiles"])
    require(sum(v["visual"] for v in counts.values()) == 13058048, "tile accounting")
    arms = {k: {field: sum((a["costs"].get(k) or a["costs"]["D"])[j]
                            if field == "tokens" else 256*v["tiles"]
                            for a, v in zip(answers, raw, strict=True) for j in range(2))
                for field in ("tokens", "visual")} for k in ("D", "LQ", "EQ", "NQ")}
    equal = sum(d["costs"]["EQ"] == d["costs"]["NQ"] for d in answers if "EQ" in d["costs"])
    audit = dict(run=metrics, pilot=smoke["metrics"], conditions=counts, full_arms=arms, equal_EN=equal,
                 pilot_native_drift=np.max([x["drift"] for x in small], axis=0).tolist(),
                 tile_hist=dict(Counter(x["tiles"] for x in raw)))
    out.mkdir()
    dump(out/"decisions.json", answers)
    dump(out/"cost.json", audit)
    dump(out/"seal.json", dict(plan=PLAN, inputs=INPUTS, capture=pin, code=digest(Path(__file__)),
                              files={k: digest(out/k) for k in ("decisions.json", "cost.json")}))
    print(len(answers), audit["pilot_native_drift"], drift, equal, digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "inputs pilot capture pin out".split():
        ap.add_argument(field, type=str if field == "pin" else Path)
    run(*vars(ap.parse_args()).values())
