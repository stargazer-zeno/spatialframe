"""Paired sensitivity to answer mass and matched strong controls for MQ41.

Usage: python -B scripts/mq41_score.py MQ16 MQ28 MQ40_FIT MQ41_FIT NEW.json
The two models and all archived parameters must be present before scoring.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_data import MODELS, SEED
from mq25_score import sign
from mq30_data import labels
from mq34_stats import effect, score
from mq41_fit import ARMS, METHODS, RUNS, code, population, split, validate

SWEEPS = {"base": ("LB", "RB"), "calibration": ("BL", "BR"), "both": ("LL", "RR")}


def bootstrap(groups):
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max()+1)
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), 10000), g


def changes(a, b, y):
    x, z = sign(a), sign(b)
    return dict(left_to_right=int(((x == -1) & (z == 1)).sum()),
                right_to_left=int(((x == 1) & (z == -1)).sum()),
                flip=float((x != z).mean()), right_shift=float((z == 1).mean()-(x == 1).mean()),
                margin_shift=float((b-a).mean()),
                net=float(((z == y[:, None]).sum()-(x == y[:, None]).sum())/4))


def sensitivity(margin, y, h, groups):
    result = {}
    for subset, mask in (("paired", h != 0), ("fallback", h == 0), ("all", np.ones(len(y), bool))):
        by = {}
        for sweep, (first, last) in SWEEPS.items():
            a, b = [margin[ARMS.index(k)][:, mask] for k in (first, last)]
            by[sweep] = {k: changes(u, v, y[mask]) for k, u, v in zip(METHODS, a, b)}
        result[subset] = by
    pairs = h != 0
    m = margin[:, METHODS.index("M")][:, pairs]
    def flips(key):
        a, b = [sign(m[ARMS.index(arm)]) for arm in SWEEPS[key]]
        return (a != b).mean(1)
    result["difference"] = effect(*bootstrap(groups[pairs]), flips("calibration"), flips("base"))
    return result


def evaluate(margin, y, h, groups):
    require(np.isin(y, [-1, 1]).all() and len(y) == len(h) == len(groups), "alignment")
    pred = sign(margin)
    means = {}
    for arm, p in zip(ARMS, pred):
        hits = p == y[None, :, None]
        means[arm] = {k: [float(t.sum()/4), int(t.all(1).sum()), float(t[y == -1].mean()),
                          float(t[y == 1].mean())] for k, t in zip(METHODS, hits)}
    before, after = [pred[ARMS.index(k)] for k in ("NN", "BB")]
    checked = score(dict(zip(METHODS, after), h=h), y, groups)
    m, n = [v[METHODS.index("M")] == y[:, None] for v in (after, before)]
    draws = bootstrap(groups)
    gains = dict(mean=effect(*draws, m.mean(1), n.mean(1)), all=effect(*draws, m.all(1), n.all(1)))
    passed = checked["robust"] and all(x["ci"][0] > 0 for x in gains.values())
    return dict(outcomes=means, balanced=checked, M_BB_minus_NN=gains, passed=passed,
                sweeps=sensitivity(margin, y, h, groups))


def assemble(fit, ref, spec, key):
    h = spec["h"]
    with np.load(fit/(key+".npz"), allow_pickle=False) as raw, (
            np.load(ref/(key+".npz"), allow_pickle=False)) as old:
        out = {}
        for name in RUNS:
            _, target = split(spec, name)
            before = old["reference"] if name == "standard" else old[name+"_XX"][0]
            validate(raw[name], before, h[target])
            axis = name.rstrip("01")
            if axis not in out:
                out[axis] = np.full((len(ARMS), len(METHODS), len(h), 4), np.nan)
            require(np.isnan(out[axis][:, :, target]).all(), "overlap")
            out[axis][:, :, target] = raw[name]
        require(all(np.isfinite(v).all() for v in out.values()), "missing predictions")
        return out


def run(source, previous, ref, fit, out):
    seal = load(fit/"seal.json")
    required = {k+s+".npz" for k in MODELS for s in [""]+["_"+name for name in RUNS]}
    require(seal["code"] == code() and set(seal["files"]) == required, "incomplete")
    verify(fit, seal["files"])
    _, idx, spec = population(source, previous, ref)
    pred = {k: assemble(fit, ref, spec, k) for k in MODELS}
    ids = spec["index"]
    y = labels(idx, ("hand",))[spec["hand"][ids]]
    results = {}
    for k, data in pred.items():
        results[k] = {}
        for axis, values in data.items():
            result = evaluate(values, y, spec["h"], spec["groups"][ids])
            results[k][axis] = result
            print(k, axis, result["sweeps"]["difference"], "pass", result["passed"], flush=True)
    gate = all(v["passed"] for m in results.values() for v in m.values())
    sensitive = all(v["sweeps"]["difference"]["ci"][0] > 0 if axis == "standard" else
                    v["sweeps"]["difference"]["points"] > 0
                    for m in results.values() for axis, v in m.items())
    dump(out, dict(results=results, passed=gate, calibration_more_sensitive=sensitive,
                   fields=["mean_correct", "all_correct", "left_recall", "right_recall"], seed=SEED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "ref", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
