"""Freeze MQ116 route decisions and budgets, excluding labels.

python -B scripts/mq116_decode.py MQ93 MQ101 MQ115 RUN VIEWS_SHA CAPTURE_SHA_OR_none NEW
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require, sign
from mq91_decode import margins
import mq116_inputs as inputs
import mq116_capture as capture


def routes(d):
    single = d["side"] != 0
    pair = d["question"]
    empty = np.zeros_like(pair)
    require(not np.any((pair | single) & ~d["gap"]), "unavailable route")
    return dict(K=(empty, empty), Q=(pair, empty), S=(empty, single),
                P=(pair, single & ~pair), V=(pair & ~single, single))


def budget(d, pair, single, replacement):
    require(not np.any(pair & single), "multiple actions")
    tile = d["tiles"]
    unique = np.where(d["gap"] & ~pair, tile, 2*tile)
    cost = np.where(pair, replacement, d["cost_E"])
    return dict(inputs=2*int(sum(~single)), tiles=int(sum(2*tile[~single])),
                encoded_tiles=int(sum(unique[~single])), tokens=int(sum(cost[~single])))


def recovery(d, rows):
    ix = np.flatnonzero(d["question"])
    inputs.same([r["i"] for r in rows], d["ids"][ix])
    delta = []
    for a in capture.PROMPTS:
        pred, cost = np.zeros(len(d["ids"]), int), np.zeros(len(d["ids"]), int)
        for j, (i, r) in enumerate(zip(ix, rows, strict=True)):
            v = r["scores"][a]
            require(v["tiles"] == d["tiles"][i] and v["views"] == len(v["tokens"]) == 2
                    and min(v["tokens"]) > v["tiles"]*256, "capture budget")
            pred[i] = sign(margins(v["logits"], False).mean())*d["order"][i]
            cost[i] = sum(v["tokens"])
            if a == "E":
                delta.append(float(np.max(np.abs(np.subtract(v["logits"], d["archived"][j])))))
        if a == "E":
            inputs.same(pred[ix], d["restore"][ix])
            inputs.same(cost[ix], d["cost_restore"][ix])
            require(max(delta) <= .25, "explicit drift")
        else:
            d["restore_"+a], d["cost_restore_"+a] = pred, cost
    return max(delta)


def apply(d, matched):
    budgets = {}
    for arm, (pair, single) in routes(d).items():
        for k in MODELS:
            votes = np.where(pair, d[k+"_Q"], np.where(single, d["side"], d[k+"_K"]))
            inputs.same(votes, d[k+"_"+arm])
            require(not d[k+"more"][d["gap"]].any(), "gap cost")
            n = int(sum(~d["gap"]) + sum(d[k+"more"]) + 2*sum(d["gap"] & ~single))
            budgets.setdefault(k, {})[arm] = n
        for suffix in (("", "_L", "_N") if matched and pair.any() else ("",)):
            name = arm+suffix
            d["iv_"+name] = np.where(pair, d["restore"+suffix], np.where(single, d["side"], d["K"]))
            budgets.setdefault("iv", {})[name] = budget(d, pair, single, d["cost_restore"+suffix])
    return budgets


def qwen(d, prior, index, previous):
    """Charge the adaptive R policy only after proving agreement with full-pair F."""
    b = inputs.design(prior/"input")
    seal(index/"blind", inputs.SOURCES["body"])
    hist = array(index/"blind/body.npz")
    original = inputs.frozen(previous/"blind", inputs.PINS["blind"])
    take = b["part"] != "hand"
    inputs.same(d["ids"], b["ids"][take])
    inputs.same(d["ids"], hist["ids"][take])
    inputs.same(d["ids"], original["ids"])
    for k in MODELS:
        inputs.same(b[k+"_more"][take], d[k+"more"])
        inputs.same(b[k+"_R"][take], original[k+"F"])
        inputs.same(hist[k+"_L"][take], original[k+"F"])
        inputs.same(hist[k+"_D"][take], original[k+"D"])
        m, before = inputs.overlays(b[k+"_R"][take], d["rule"], d["depth"], d["gap"])
        inputs.same(m, b[k+"_M"][take])
        inputs.same(before, d[k+"_K"])
        d[k+"_D"], d[k+"_L"], d[k+"_M"] = original[k+"D"], original[k+"F"], m


def main(prior, index, previous, run, views, raw, out):
    meta = seal(run/"views", views)
    require(meta["code"] == digest(Path(inputs.__file__)) and meta["protocol"] == digest(inputs.PLAN),
            "unlocked source")
    d = array(run/"views/history.npz")
    qwen(d, prior, index, previous)
    drift = None
    if raw != "none":
        info = seal(run/"iv_raw", raw)
        require(info["code"] == digest(Path(capture.__file__)) and info["inputs"] == views and
                info["model"] == capture.REVISION and info["seed"] == capture.SEED, "capture revision")
        drift = recovery(d, load(run/"iv_raw/logits.json"))
    budgets = apply(d, drift is not None)
    out.mkdir()
    np.savez(out/"decisions.npz", **d)
    dump(out/"budget.json", dict(budgets=budgets, max_logit_drift=drift))
    dump(out/"seal.json", dict(views=views, raw=raw, code=digest(Path(__file__)),
                               plan=digest(inputs.PLAN), files={p.name: digest(p) for p in out.iterdir()}))
    print(budgets, "explicit drift", drift, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "index", "previous"):
        cli.add_argument(name, type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("views")
    cli.add_argument("raw")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
