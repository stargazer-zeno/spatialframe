"""Independently recompute MQ54 held-out decisions, interactions and intervals.

python -B scripts/mq54_verify.py BASE GRID INPUT OLD T4 T8 SCORE NEW.json
Consumes private arrays and frozen coefficients. Emits aggregate checks only.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq34_views import margins
from mq46_pairs import compare
from mq53_fit import align, FITTED
from mq54_capture import jobs, source


def single(groups, scores, h, coeff):
    """Use the original view name mapping and per-item dot products."""
    raw, position = [], []
    for specs, values in zip(groups[:3], scores[:3], strict=True):
        pairs = {s[0]: v for s, v in zip(specs, values, strict=True)}
        high, colors = margins(specs, {"pair": 0}, pairs)
        raw.append(sum(high))
        position.append(colors["pair"])
    repeat = []
    for i in (0, 2):
        a, b = scores[3][i:i+2]
        repeat.append((a[1]+b[0])-(a[0]+b[1]))
    def judge(v):
        return np.dot([v[0]*h, v[1]*h, h, 1.], coeff)
    def decide(values):
        return sign(np.asarray(values))
    return dict(B=decide([judge(v) for v in position]), H=decide(np.array(raw)/2),
                E=decide(np.array(repeat)/2), raw=decide([sum(v)*h/2 for v in position]),
                pose=decide([judge([0, 0])]),
                centered=decide([judge(np.subtract(v, position[2])) for v in position[:2]]))


def validate_rows(path, key, seal, reqs, fold, coefficients, saved, ids, use, h):
    data = path/"run"
    require(digest(data/"seal.json") == seal, "source logits")
    verify(data, load(data/"seal.json")["files"])
    mapping = {i: j for j, i in enumerate(ids)}
    count = 0
    import json
    with (data/"scores.jsonl").open() as f:
        for line, (i, _, groups, stamp) in zip(f, reqs, strict=True):
            rec = json.loads(line)
            j = mapping[i]
            require(rec["i"] == i and rec["stamp"] == stamp and use[j], "stimulus")
            params = coefficients[fold[i]]
            require(params["fold"] == fold[i], "fold mismatch")
            result = single(groups, np.asarray(rec["scores"]), h[j], params["bbh"])
            for name, v in result.items():
                require(np.array_equal(v, saved[name][j]), key+" replay "+name)
            count += 1
    require(count == use.sum(), "coverage")


def verify_one(key, full, base, grid, inputs, old, meta, truth, score, seal):
    details = load(score/"results.json")["models"][key]
    _, ids, use, group, linked, _ = align(inputs, key, meta)
    with np.load(score/(key+".npz"), allow_pickle=False) as f:
        require(np.array_equal(ids, f["ids"]), "id alignment")
        h = f["h"]
        preds = {k: f[k] for k in ("B", "H", "E", "raw", "pose", "centered")}
    with np.load(old/("joint_"+key+".npz"), allow_pickle=False) as f:
        order = {i: j for j, i in enumerate(f["ids"])}
        selected = [order[i] for i in ids]
        require(np.array_equal(f["h"][selected], h), "order replay")
        fallback = f["H"][selected][~use, None]
        require(all((p[~use] == fallback).all() for p in preds.values()), "fallback")
    reqs = jobs(base, grid, inputs, key, "train")
    validate_rows(full, key, seal["captures"][key][1], reqs, meta[2],
                  load(old/("joint_"+key+".json")), preds, ids, use, h)
    all_rows = details["subsets"]["all"]
    hit = {k: (v == truth[ids, None]).astype(int) for k, v in preds.items()}
    require(all(d.sum(0).tolist() == all_rows["correct"][k] for k, d in hit.items()), "counts")
    results = {}
    for name in ("B", "H", "E"):
        change = hit["B"][:, 0]-hit["B"][:, 1]
        if name != "B":
            change -= hit[name][:, 0]
            change += hit[name][:, 1]
        tag = "B" if name == "B" else "interaction_"+name
        report = all_rows["effects"][tag]
        for ids2, target in ((linked, "ci"), (group, "original_ci")):
            independent = compare(change, ids2)
            np.testing.assert_allclose(report[target], independent["ci"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(report["pp"], independent["pp"], atol=1e-11, rtol=0)
        results[tag] = {str(i): int(np.sum(change == i)) for i in range(-2, 3)}
    return dict(checked=int(use.sum()), fallback=int((~use).sum()), distribution=results)


def run(base, grid, inputs, old, t4, t8, score, output):
    require(digest(old/"seal.json") == FITTED, "historical coefficients")
    verify(old, load(old/"seal.json")["files"])
    seal = load(score/"seal.json")
    require(seal["config"] == source() | {"analysis": digest(Path(__file__).with_name("mq54_score.py"))},
            "analysis code")
    verify(score, seal["files"])
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    out = {}
    for key, full in (("q4", t4), ("q8", t8)):
        out[key] = verify_one(key, full, base, grid, inputs, old, meta, truth, score, seal)
        print(key, out[key], flush=True)
    dump(output, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "grid", "inputs", "old", "t4", "t8", "score", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
