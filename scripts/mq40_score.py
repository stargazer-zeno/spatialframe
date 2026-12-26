"""Score MQ40 sealed hand predictions with paired source resampling.

Usage: python -B scripts/mq40_score.py MQ16 MQ28 FIT NEW.json
Run only after mq40_fit completes for both models.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_data import SEED, MODELS
from mq30_data import labels, plan
from mq34_joint import METHODS
from mq34_stats import score, effect
from mq40_fit import design, code
from mq40_split import AXES, REPEATS, CELLS


def combine(pred, axis, hit, h):
    n = len(h)
    result = {}
    for cell in CELLS:
        r = 1 if cell == "XX" else REPEATS
        p = np.zeros((r, len(METHODS), n, 4), np.int8)
        for b in (0, 1):
            v = pred[f"{axis}{b}_{cell}"]
            mask = hit == b
            require(v.shape == (r, len(METHODS), mask.sum(), 4)
                    and np.isin(v, (-1, 0, 1)).all(), "prediction layout")
            p[:, :, mask] = v
        require((p[:, :, h == 0] == p[:, :1, h == 0]).all(), "fallback")
        result[cell] = p
    for a, b, k in (("XX", "XR", "H"), ("RX", "RR", "H"),
                    ("XX", "RX", "BBh"), ("XR", "RR", "BBh")):
        mask = h != 0 if k == "BBh" else np.ones(n, bool)
        j = METHODS.index(k)
        require((result[a][:, j, mask] == result[b][:, j, mask]).all(), "factor inconsistency")
    return result


def report(pred, target, h, y, groups):
    y, h, groups = y[target], h[target], groups[target]
    q = {k: v[:, :, target] for k, v in pred.items()}
    reference = dict(zip(METHODS, q["XX"][0]))
    full = score(dict(reference, h=h), y, groups)
    left_right = {}
    for name, v in reference.items():
        left_right[name] = [float((v[y == s] == s).mean()) if np.any(y == s) else None
                            for s in (-1, 1)]
    means = {c: {k: (v[:, j] == y[None, :, None]).mean(axis=(0, 2))
                 for j, k in enumerate(METHODS)} for c, v in q.items()}
    totals = {c: {k: float(v.sum()) for k, v in table.items()} for c, table in means.items()}
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max()+1)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), 10000)
    contrast = {}
    for c, table in means.items():
        table["M-BBh"] = table["M"]-table["BBh"]
    for k in ("M", "H", "BBh", "M-BBh"):
        contrast[k] = effect(w, g, means["XX"][k], means["RR"][k])
    return dict(transfer=full, recalls=left_right, right=int((y == 1).sum()),
                means=totals, XX_minus_RR=contrast)


def run(source, previous, fit, out):
    seal = load(fit/"seal.json")
    expected = {"masks.npz"} | {k+s+".npz" for k in MODELS
                                for s in ("", "_hold0", "_hold1", "_role0", "_role1")}
    require(set(seal["files"]) == expected and seal["code"] == code()
            and seal["models"] == MODELS and seal["methods"] == list(METHODS), "incomplete")
    verify(fit, seal["files"])
    public, idx, folds, parts = plan(source)
    spec = design(public, idx, folds, parts, previous)
    with np.load(fit/"masks.npz", allow_pickle=False) as saved:
        require(set(saved) == set(spec) and all(np.array_equal(saved[k], v)
                for k, v in spec.items()), "mask mismatch")
    index, h = spec["index"], spec["h"]
    g = spec["groups"][index]
    y = labels(idx, ("hand",))[spec["hand"][index]]
    results = {}
    for model in MODELS:
        with np.load(fit/(model+".npz"), allow_pickle=False) as pred:
            base = score(dict(zip(METHODS, pred["reference"]), h=h), y, g)
            result = dict(baseline=base)
            for axis in AXES:
                hit = spec[axis][index]
                joint = combine(pred, axis, hit, h)
                for suffix, target in (("", np.ones(len(h), bool)), ("0", ~hit), ("1", hit)):
                    r = report(joint, target, h, y, g)
                    if suffix:
                        allowed = spec[axis+suffix][0]
                        r["fold_counts"] = [
                            [int((allowed & (spec["folds"] != k)).sum()),
                             int((allowed[index] & (spec["folds"][index] != k) & (h != 0)).sum())]
                            for k in range(4)]
                    result[axis+suffix] = r
        results[model] = result
        for axis in ("hold0", "hold1", "hold", "role0", "role1", "role"):
            r = result[axis]
            print(model, axis, r["transfer"]["n"], r["means"]["XX"],
                  "robust", r["transfer"]["robust"])
    gate = all(result[k]["transfer"]["robust"] for result in results.values()
               for k in ("hold0", "hold1", "role"))
    dump(out, dict(results=results, passed=gate, repeats=REPEATS, seed=SEED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
