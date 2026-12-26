"""Fit object-to-hand readouts on held-out nouns or photographs.

Run python -B scripts/mq24_fit.py INPUT NEW. The INPUT directory comes from
mq24_data.py. Writes private fold parameters, predictions and checksums.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq23_arms import fold
from mq24_data import load, SEED
from mq24_geometry import design, choose, BLOCKS

MODEL = (*BLOCKS, "slots", "screen")
CASES = {"main": ("main", "noun"), "photo": ("main", "photo"), "offset": ("offset", "noun")}


def train(x, y):
    """Newton steps on fold-only logistic loss with fixed L2 regularization."""
    if not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid training target")
    rms = np.sqrt((x*x).mean(0))
    rms[rms < 1e-12] = 1.
    z = x/rms
    beta = np.zeros(z.shape[1])
    penalty = np.eye(len(beta))*.01
    for step in range(31):
        logits = z @ beta
        p = np.exp(-np.logaddexp(0., -logits))
        g = z.T @ (p-y)/len(y) + .01*beta
        norm = float(np.max(np.abs(g)))
        if norm < 1e-9:
            break
        if step == 30:
            raise ArithmeticError("logistic fit failed to converge")
        h = ((z.T*(p*(1.-p))) @ z)/len(y) + penalty
        beta -= np.linalg.solve(h, g)
    return dict(steps=step, residual=norm, weights=(beta/rms).tolist(), rms=rms.tolist())


def splits(rows, how):
    if how not in ("noun", "photo"):
        raise ValueError("invalid split")
    key = [r["name"] if how == "noun" else fold(r["photo"]) for r in rows]
    for val in sorted(set(key)):
        test = [i for i, v in enumerate(key) if v == val]
        photos = {rows[i]["photo"] for i in test}
        fit = [i for i, v in enumerate(key) if v != val and rows[i]["photo"] not in photos]
        if not fit or not test or any(rows[i]["photo"] in photos for i in fit):
            raise ValueError("invalid photograph split")
        if how == "noun" and any(rows[i]["name"] == val for i in fit):
            raise ValueError("noun leakage")
        yield val, fit, test


def score_fold(rows, x, fit, test):
    """Nothing in this function accesses a held-out target or body side."""
    y = np.asarray([rows[i]["target"] for i in fit])
    votes = Counter()
    for i, label in zip(fit, y):
        votes[rows[i]["name"]] += 2*int(label)-1
    global_vote = int(2*y.sum() > len(y))
    pred = {"noun_vote": [int(votes[r["name"]] > 0) if r["name"] in votes else global_vote
                          for r in (rows[i] for i in test)]}
    weights = {k: train(x[k][fit], y) for k in MODEL}
    for key, data in x.items():
        b = weights[key if key in MODEL else "WAF"]["weights"]
        pred[key] = [choose(v) for v in data[test] @ b]
    return pred, weights


def fit_case(rows, how, x, fixed, mismatch, folder, name):
    predictions = [None for _ in rows]
    summary = []
    for val, fit, test in splits(rows, how):
        pred, weights = score_fold(rows, x, fit, test)
        summary.append(dict(held=val, n_train=len(fit), n_test=len(test),
                            purged=len(rows)-len(fit)-len(test), models=weights))
        for j, i in enumerate(test):
            if predictions[i] is not None:
                raise ValueError("duplicate prediction")
            out = dict(fixed[i], **{k: vals[j] for k, vals in pred.items()})
            if "wrong" in out and i not in mismatch:
                del out["wrong"]
            predictions[i] = dict(index=i, pred=out, swap=mismatch.get(i))
    if None in predictions:
        raise ValueError("missing prediction")
    dump(folder/(name+".models.json"), summary)
    with (folder/(name+".jsonl")).open("x") as f:
        for r in predictions:
            print(json.dumps(r, sort_keys=True, allow_nan=False), file=f)
    print(name, len(summary), "folds", len(rows), "rows", sum(r["purged"] for r in summary),
          "purges", len(mismatch), "substitutions", flush=True)


def code():
    p = Path(__file__)
    return {f.name: digest(f) for f in (p, p.with_name("mq24_geometry.py"),
                                         p.with_name("mq23_arms.py"))}


def run(folder, new):
    if not __debug__:
        raise RuntimeError("use assertions")
    new.mkdir(parents=True, exist_ok=False)
    for v in ("main", "offset"):
        rows = load(folder, v)
        x, fixed, mismatch = design(rows, SEED, v == "main")
        for name, (version, how) in CASES.items():
            if version == v:
                matrices = x if name == "main" else {k: x[k] for k in MODEL}
                fit_case(rows, how, matrices, fixed, mismatch if name == "main" else {}, new, name)
    dump(new/"seal.json", dict(inputs=digest(folder/"seal.json"), code=code(), seed=SEED,
                               files={p.name: digest(p) for p in new.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("new", type=Path)
    run(**vars(cli.parse_args()))
