"""Paired evaluation of sealed MQ73 actions on historical training answers.

python -B scripts/mq73_score.py BASE MQ61 MQ69 MQ72 CAPTURE NEW
Outputs aggregate costs, coverage, diagnostics, intervals and preset gates.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require
from mq25_score import sign
from mq61_score import array
from mq69_score import truth
from mq72_agent import RULES
from mq72_observe import PARTS
from mq72_score import resample, compare
from mq73_deploy import sealed, ARMS, MODELS


def subsets(bank, prog, fixed):
    freq = Counter(bank["text"])
    live = prog["L"] != 0
    old = fixed["P"] != 0
    outside = ~np.isin(fixed["code"], list(RULES))
    rest = ~(old & np.isin(fixed["code"], ["up", "raised_heel"]))
    return dict(all=np.ones(len(live), bool), active=live, rest=rest,
                singleton=np.array([freq[t] == 1 for t in bank["text"]]),
                uncovered_wording=outside, new_live=live & outside,
                both=live & old, new_only=live & ~old, old_only=old & ~live,
                different=live & old & (fixed["P"] != prog["L"]),
                **{k: bank["part"] == k for k in PARTS},
                **{"use_"+k: live & (prog["code"] == k) for k in RULES})


def metrics(d, source, prev, bank, prog, y, masks, sample):
    h = bank["h"]
    pair = np.flatnonzero(h)
    first = sign(source["screen"][pair, source["j"][pair]])*h[pair]
    wrong = np.zeros(len(y), bool)
    right = wrong.copy()
    wrong[pair] = (first != y[pair]) & (d["F"][pair] != y[pair])
    right[pair] = (first == y[pair]) & (d["F"][pair] == y[pair])
    arms = {}
    for k in ARMS:
        pred = d[k]
        c = prev[(k if k in ("F", "D") else "R")+"_calls"]
        cost = int(c.sum(0) @ [1, 1, 2])
        require(cost == {"F": 1136, "D": 1218}.get(k, 1026), "cost")
        if k in ("L", "M", "S"):
            off = prog[k] == 0
            np.testing.assert_array_equal(pred[off], d["R"][off])
        arms[k] = dict(correct=int(sum(pred == y)), inputs=cost,
                       unanswered=int(sum(pred == 0)))
    gaps = {k: compare(d["L"], d[k], y, sample) for k in ARMS if k != "L"}
    gaps["M_vs_R"] = compare(d["M"], d["R"], y, sample)
    hit = d["L"] == y
    ref = d["R"] == y
    breakdown = {}
    for k, m in masks.items():
        breakdown[k] = dict(n=int(m.sum()), live=int(sum(m & masks["active"])),
            **{a: int(sum(m & (d[a] == y))) for a in ("L", "R", "S", "P", "M")},
            gain=int(sum(m & hit & ~ref)), harm=int(sum(m & ref & ~hit)),
            both_wrong=int(sum(m & wrong)), saved=int(sum(m & wrong & hit)),
            both_right=int(sum(m & right)), spoiled=int(sum(m & right & ~hit)))
    return dict(arms=arms, gaps=gaps, breakdown=breakdown)


def gates(models):
    checks = {}
    for k in MODELS:
        m = models[k]
        b = m["breakdown"]
        checks[k] = dict(above_R=m["gaps"]["R"]["ci"][0] > 0,
                         above_S=m["gaps"]["S"]["ci"][0] > 0,
                         matches_P=b["all"]["L"] >= b["all"]["P"],
                         remaining=b["rest"]["L"] > b["rest"]["R"],
                         parts=all(b[p]["L"] >= b[p]["R"] for p in PARTS))
    return dict(checks=checks, advance=all(all(c.values()) for c in checks.values()))


def run(base, prior, mq69, old, folder, root):
    sealed(old, folder, root)
    bank = array(old/"observe/bank.npz")
    prog = array(root/"predictions/programs.npz")
    masks = subsets(bank, prog, array(old/"predictions/programs.npz"))
    require(sum(masks["rest"]) == 497, "fixed ablation")
    _, info = truth(base, prior, mq69)
    y, group, _, parts = info["mirror"]
    np.testing.assert_array_equal(group, bank["group"])
    np.testing.assert_array_equal(parts, bank["part"])
    sample = resample(group)
    models = {}
    for k in MODELS:
        d = array(root/"predictions"/(k+".npz"))
        prev = array(old/"predictions"/(k+".npz"))
        source = array(mq69/"data"/f"{k}_mirror.npz")
        m = metrics(d, source, prev, bank, prog, y, masks, sample)
        models[k] = m
        print(k, {s: a["correct"] for s, a in m["arms"].items()}, m["gaps"]["R"])
        print(k, m["breakdown"]["all"])
    judge = gates(models)
    print(judge)
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=models, decisions=judge,
         predictions=digest(root/"predictions/seal.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "mq69", "old", "folder", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
