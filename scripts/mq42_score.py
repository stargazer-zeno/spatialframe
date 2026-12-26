"""Score MQ42 selections, interventions and same-prompt pairs after sealing.

Usage: python -B scripts/mq42_score.py MQ16 MQ28 MQ40_FIT RUN NEW.json
All metrics use historical training questions. Writes aggregate counts only.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import require, load
from mq16_score import pairs
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import labels
from mq34_stats import effect
from mq41_score import bootstrap
from mq42_policy import flags, screen, RULES
from mq42_run import population, MODELS, AXES, BUDGET, code

CONTROLS = ("M", "margin", "conflict_option", "BBh")


def cross(eligible, conflict, sensitive, color, miss):
    def tally(mask):
        return dict(versions=int(mask.sum()), images=int(mask.any(1).sum()),
                    errors=int((mask & miss).sum()), color_changes=int((mask & color).sum()))
    return {a+b: tally(eligible & c & p) for a, c in (("agree_or_tie", ~conflict),
            ("conflict", conflict)) for b, p in (("_stable", ~sensitive), ("_sensitive", sensitive))}


def matched(pred, hit, pair, conflict, pressure):
    left, right = pair.T
    def event(mask):
        return int((mask[left] | mask[right]).sum())
    return dict(n=len(pair), conflict=event(conflict), sensitive=event(pressure),
                methods={k: dict(both=float((ok[left] & ok[right]).sum()/4),
                                 same=float((pred[k][left] == pred[k][right]).sum()/4))
                         for k, ok in hit.items()})


def score(d, pred, y, groups, pair):
    h = d["h"]
    eligible = h != 0
    require(np.isin(y, [-1, 1]).all() and y.shape == h.shape == groups.shape
            and np.array_equal(pred["M"], sign(d["m"])), "alignment")
    slots = np.broadcast_to(eligible[:, None], d["m"].shape)
    conflict, pressure = flags(slots, d["s"], d["b"], d["lo"], d["hi"])
    color = slots & (sign(d["b"]) != sign(d["b"][:, [1, 0, 3, 2]]))
    hit = {k: p == y[:, None] for k, p in pred.items()}
    miss = ~hit["M"]
    bad = miss & slots
    review, methods = {}, {}
    chosen = screen(d, BUDGET)
    captured = {}
    for k in RULES:
        sel = d[k]
        require(np.array_equal(chosen[k], sel) and (sel.sum(0) == BUDGET).all(), "budget")
        captured[k] = (sel & miss).mean(1)
        review[k] = dict(errors=float(captured[k].sum()),
                         recall=float((sel & miss).sum()/bad.sum()) if bad.any() else None,
                         precision=float((sel & miss).sum()/sel.sum()),
                         overlap_margin=float((sel & d["margin"]).sum()/4),
                         color_changes=float((sel & color).sum()/4),
                         sensitive=float((sel & pressure).sum()/4))
    for k, ok in hit.items():
        methods[k] = dict(mean=float(ok.sum()/4), all=int(ok.all(1).sum()),
                          gains=float((miss & ok).sum()/4), losses=float((hit["M"] & ~ok).sum()/4),
                          ties=int((pred[k] == 0).sum()))
    draws = bootstrap(groups[eligible])
    detect = {k: effect(*draws, captured[k][eligible], captured["margin"][eligible])
              for k in RULES if k != "margin"}
    for item in detect.values():
        item["questions"] = item["points"]*eligible.sum().item()/100
        item["question_ci"] = [v*eligible.sum().item()/100 for v in item["ci"]]
    draws = bootstrap(groups)
    ref = hit["conflict"]
    tests = {k: dict(mean=effect(*draws, ref.mean(1), hit[k].mean(1)),
                     all=effect(*draws, ref.all(1), hit[k].all(1))) for k in CONTROLS}
    both = pair[eligible[pair].all(1)]
    return dict(review=review, methods=methods, capture_minus_margin=detect, conflict_minus=tests,
                eligible_errors=float(bad.sum()/4), fallback_errors=int(miss[~eligible, 0].sum()),
                ties=int((slots & ((sign(d["s"]) == 0) | (sign(d["b"]) == 0))).sum()),
                table=cross(slots, conflict, pressure, color, miss),
                pairs={k: matched(pred, hit, v, conflict, pressure)
                       for k, v in (("all", pair), ("paired", both))})


def run(source, previous, parent, folder, out):
    files = {k+"_"+a for k in MODELS for a in AXES}
    for name, expected in (("seal.json", {f+"_answers.npz" for f in files} | {"selection.json"}),
                           ("selection.json", {f+".npz" for f in files})):
        seal = load(folder/name)
        require(seal["code"] == code() and set(seal["files"]) == expected, "incomplete")
        verify(folder, seal["files"])
    public, idx, spec = population(source, previous, parent)
    ids = spec["hand"][spec["index"]]
    y = labels(idx, ("hand",))[ids]
    groups = spec["groups"][spec["index"]]
    pair = pairs([public[i] for i in ids], y)
    require((groups[pair[:, 0]] == groups[pair[:, 1]]).all()
            and len(np.unique(pair)) == pair.size, "pair leakage")
    results = {}
    found, helped = True, True
    for key in MODELS:
        results[key] = {}
        for axis in AXES:
            name = key+"_"+axis
            with np.load(folder/(name+".npz"), allow_pickle=False) as file, (
                    np.load(folder/(name+"_answers.npz"), allow_pickle=False)) as answers:
                require(np.array_equal(file["h"], spec["h"]), "candidate order")
                r = score(dict(file), dict(answers), y, groups, pair)
            results[key][axis] = r
            detect = r["capture_minus_margin"]["conflict"]
            tests = r["conflict_minus"]
            if axis == "standard":
                found &= detect["ci"][0] > 0
                helped &= all(v["ci"][0] > 0 for t in tests.values() for v in t.values())
            else:
                found &= detect["points"] > 0
                helped &= all(v["points"] > 0 for v in tests["margin"].values())
            print(key, axis, "capture delta", detect["questions"], "review vs M",
                  tests["M"]["mean"]["points"], flush=True)
    dump(out, dict(budget=BUDGET, detection_pass=bool(found), review_pass=bool(helped), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "previous", "parent", "folder", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
