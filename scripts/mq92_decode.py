"""Blind reconstruction and cost ledger for the MQ92 training probe.

python -B scripts/mq92_decode.py MQ91 PILOT CAPTURE CAPTURE_PIN NEW
Uses only the pinned historical decisions, inputs, and new responses.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq91_decode import margins
from mq91_views import active, layout
from mq92_capture import PLAN, INPUTS, code, design, sample, candidates
from mq92_slots import MISMATCH, geometry, grids, specs

PAST = "99def0275e77b0c4c2a218df3b8f3e11b91a5ca00ebc59682979aa682f344946"


def decisions(r, old, raw):
    require(old["i"] == r["i"] and bool(r["xy"]) == (raw is not None), "rows")
    mapping = dict(D="D", L="LQ", E="EQ")
    pred = {k: old["pred"][name] for k, name in mapping.items()}
    strength = {k: old["strength"].get(name, old["strength"]["D"]) for k, name in mapping.items()}
    meta = dict(i=r["i"], pred=pred, strength=strength, lengths={}, geom=None)
    if raw is None:
        require(pred["D"] == pred["L"] == pred["E"], "shared fallback")
        for k in "CXMRG":
            pred[k] = pred["D"]
        return meta
    keys = [k for k, _, _ in specs(r)]
    n = math.prod(layout(r["photo"]["size"]))
    require(raw["i"] == r["i"] and keys == raw["keys"] and len(keys) ==
            len(raw["logits"]) == len(raw["tokens"]), "input mapping")
    require(raw["tiles"] == n+int(n > 1) and raw["views"] == 6
            and raw["calls"] == 2+2*int(active(r)) and
            raw["tiles"]*256+18 < min(raw["tokens"]) <= max(raw["tokens"]) < 4096
            and sum(raw["tokens"]) == raw["padded"], "dimensions")
    meta["geom"] = geometry(*grids(r))
    matched = {}
    for i in range(0, len(keys), 2):
        k = keys[i]
        sizes = raw["tokens"][i:i+2]
        require(k == keys[i+1] and k not in pred and
                matched.setdefault(k in MISMATCH, sizes) == sizes, "token budget")
        meta["lengths"][k] = sizes
        v = margins(raw["logits"][i:i+2], False)*r["h"]
        strength[k] = v.tolist()
        pred[k] = int(sign(v.mean()))
    return meta


def run(history, pilot, capture, pin, out):
    rows = design(history/"inputs")
    past = seal(history/"decode", PAST)
    require(past["inputs"] == INPUTS, "old inputs")
    prior = load(history/"decode/decisions.json")
    meta = seal(capture, pin)
    trial = seal(pilot, meta["pilot"])
    for stage, log in (("smoke", trial), ("train", meta)):
        require(log["plan"] == PLAN and log["inputs"] == INPUTS and log["mode"] == stage
                and log["code"] == code(), "source and protocol")
    data, small = [read(p/"raw.jsonl") for p in (capture, pilot)]
    require([v["j"] for v in data] == candidates(rows) and [v["j"] for v in small] == sample(rows),
            "row order")
    new = {v["j"]: v for v in data}
    diffs = []
    for test in small:
        main = new[test["j"]]
        require(all(main[k] == test[k] for k in ("i", "keys", "tokens", "tiles", "padded", "calls", "views"))
                and 0 <= test["drift"] <= 1, "pilot")
        diffs.append(float(np.max(np.abs(np.subtract(test["logits"], main["logits"])))))
    metrics = meta["metrics"]
    require(max(diffs) == metrics["pilot_max"] <= .25 and metrics["seed"] == 20261227, "pilot replay")
    answers = [decisions(r, old, new.get(j)) for j, (r, old) in enumerate(zip(rows, prior, strict=True))]
    counts = {}
    for v in data:
        for k, length in zip(v["keys"], v["tokens"], strict=True):
            counts.setdefault(k, Counter()).update(inputs=1, tokens=length, visual=256*v["tiles"]+18)
    require(metrics["inputs"] == sum(x["inputs"] for x in counts.values()) == 7542 and
            sum(x["visual"] for x in counts.values()) == 11460608+7542*18 and
            metrics["tokens"] == metrics["padded"] == sum(x["tokens"] for x in counts.values()) and
            metrics["batches"] == sum(v["calls"] for v in data) and
            metrics["views"] == sum(v["views"] for v in data) and
            metrics["tiles"] == sum(v["tiles"]*v["views"] for v in data), "cost")
    old_cost = load(history/"decode/cost.json")
    extra = sum(v["tiles"] for v in data)
    prior_e = old_cost["full_arms"]["EQ"]
    fallback = sum(sum(prior[j]["costs"]["D"]) for j in range(len(rows)) if j not in new)
    delta = counts["C"]["tokens"]+fallback-prior_e["tokens"]
    ledger = dict(run=metrics, pilot=trial["metrics"], costs=counts,
                  pilot_max_single=max(row["drift"] for row in small),
                  full_E=prior_e, full_C=dict(tokens=counts["C"]["tokens"]+fallback,
                                              visual=prior_e["visual"]+870*18),
                  C_minus_E=dict(extra_views=435, extra_tiles=extra, extra_tokens=delta,
                                 added_region_tokens=870*18, additional_lm_calls_per_query=0),
                  same_scene_views=435*2, single_arm_C_tiles_for_pairs=extra*3,
                  single_arm_E_tiles_for_pairs=extra*2)
    out.mkdir()
    dump(out/"decisions.json", answers)
    dump(out/"cost.json", ledger)
    dump(out/"seal.json", dict(plan=PLAN, inputs=INPUTS, previous=PAST, capture=pin,
                              code=digest(Path(__file__)),
                              files={k: digest(out/k) for k in ("decisions.json", "cost.json")}))
    print(out.resolve(), metrics["inputs"], max(diffs), ledger["C_minus_E"], digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in "history pilot capture pin out".split():
        ap.add_argument(key, type=str if key == "pin" else Path)
    run(**vars(ap.parse_args()))
