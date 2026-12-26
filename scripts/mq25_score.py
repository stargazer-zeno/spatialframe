"""Score the sealed MQ25 nested predictions on MirrorQA training hand rows.

Usage: python -B scripts/mq25_score.py MQ16 AUX FIT NEW.json. No training,
test split access, adaptive control selection or row-level public output.
"""
import argparse
from pathlib import Path
import re

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require, verify
from mq16_score import pairs, Cluster
from mq23_transfer import verify as pins
from mq25_data import locked, MODELS, MQ16, SEED
from mq25_fit import code, verify_split
from mq25_heads import DRAWS

BASES = ("direct", "base", "combined")
CONTROLS = ("quadratic", "rotated", "square", "cross", "y_curve")
AUX = ("uv", "centered", "roll", "text")
META = ("index", "permuted", "null_mean", *AUX)


def sign(x):
    return np.sign(np.where(abs(x) <= 1e-12, 0., x))


def hits(v, y):
    return (sign(v) == y[:, None]).all(1)


def rates(v, y):
    s = sign(v)
    ok = s == y[:, None]
    joint = ok.all(1)
    levels = []
    for label in (-1, 1):
        use = y == label
        levels.append(dict(n=int(use.sum()), both=int(joint[use].sum())))
    balanced = None
    if all(i["n"] for i in levels):
        balanced = .5*sum(i["both"]/i["n"] for i in levels)
    return dict(n=len(y), orders=ok.sum(0).tolist(), both=int(joint.sum()),
                ties=int((s == 0).sum()), changed=int((s[:, 0] != s[:, 1]).sum()),
                levels=levels, balanced=balanced)


def factors(view, tags):
    """These counts measure agreement with auxiliary predictions, not annotations."""
    a, b = tags.T
    u, v = view.transpose(2, 0, 1)
    x = sign(u) == a[:, None]
    z = sign(v) == b[:, None]
    composed = sign(u*v) == (a*b)[:, None]
    both = x & z
    cancelled = ~x & ~z & composed
    require(np.array_equal(both | cancelled, composed), "composition accounting")
    return dict(action=rates(u, a), identity=rates(v, b), composed=rates(u*v, a*b),
                both_steps=int(both.all(1).sum()), two_wrong=int(cancelled.all(1).sum()),
                one_each=int((composed.all(1) & ~both.all(1) & ~cancelled.all(1)).sum()))


def summarize_random(draws, target, observed):
    """Paired shuffled and aligned runs use the same supervision and feature budget."""
    require(draws.shape == (len(target), 2, 2, DRAWS), "randomization shape")
    h = (sign(draws) == target[:, None, None, None]).all(axis=1).sum(axis=0)
    stats = {}
    for name, x, ref in (("total", h[1], observed[1]), ("gain", h[1]-h[0], observed[1]-observed[0])):
        stats[name] = dict(observed=int(ref), mean=float(x.mean()), ge=int((x >= ref).sum()),
                           min=int(x.min()), max=int(x.max()), p95=float(np.percentile(x, 95)),
                           median=float(np.median(x)))
    return stats


def gate(arms, contrasts, diagnostic, randomized):
    m = arms["product"]
    criteria = dict(
        gains=all(contrasts[k]["delta_pp"] >= 3 and contrasts[k]["ci_pp"][0] > 0 for k in BASES),
        controls=all(m["both"] >= arms[k]["both"] for k in CONTROLS),
        shuffled=m["both"] >= randomized["total"]["p95"],
        pairs=m["four"] >= arms["direct"]["four"],
        mechanism=all(diagnostic[key]["balanced"] > .5 for key in ("action", "identity")),
        rare=diagnostic["identity"]["levels"][1]["both"]*2 >= diagnostic["identity"]["levels"][1]["n"])
    return dict(criteria=criteria, passed=all(criteria.values()))


def evaluate(pred, y, rows, tags, folds):
    present = tags[:, 1] != 0
    target = y[present]
    labels = tags[present]
    a, b = labels.T
    require(len(y) == 324 and len(target) == 184 and (b > 0).sum() == 26, "subject drift")
    ix = pairs(rows, y)
    require(len(ix) == 17 and np.array_equal(folds[ix[:, 0]], folds[ix[:, 1]]), "pair drift")
    questions = np.array([r["question"] for r in rows])
    held = np.array([bool(re.search(r"\b(hold|holds|held|holding)\b", q, re.I)) for q in questions])
    require(held.sum() == 239 and (held & present).sum() == 131, "hold overlap")
    masks = dict(covered=present, no_teacher=~present, rare=tags[:, 1] > 0,
                 usual=tags[:, 1] < 0, hold=held, hold_covered=held & present)
    score, hit = {}, {}
    for key, margins in pred.items():
        if key in META:
            continue
        require(margins.shape == (len(y), 2), "bad margin shape")
        h = hits(margins, y)
        hit[key] = h
        score[key] = dict(**rates(margins, y), four=int(h[ix].all(1).sum()),
                          folds=[int(h[folds == k].sum()) for k in range(4)],
                          subsets={k: int(h[t].sum()) for k, t in masks.items()},
                          mse=float(np.mean((y[:, None]-margins)**2)))
    require(score["direct"]["four"] == 9, "historical pair replay")
    cluster = Cluster(questions)
    diffs = {k: cluster.diff(hit["product"], h) for k, h in hit.items() if k != "product"}
    random = summarize_random(pred["permuted"], y, (score["base"]["both"], score["product"]["both"]))
    diag = {k: factors(pred[k][present], labels) for k in AUX}
    teacher = dict(composed=int((a*b == target).sum()), reverse=int((-a == target).sum()),
                   rare_composed=int(((a*b == target) & (b > 0)).sum()),
                   rare_reverse=int(((-a == target) & (b > 0)).sum()),
                   mismatch=int((a*b != target).sum()))
    return dict(arms=score, versus=diffs, teacher=teacher, agreement=diag, permutation=random,
                gate=gate(score, diffs, diag["uv"], random),
                questions=len(set(questions)), pairs=len(ix),
                subsets={k: int(t.sum()) for k, t in masks.items()})


def run(source, aux, fit, out):
    if not __debug__:
        raise RuntimeError("use assertions")
    seal = load(fit/"seal.json")
    require(seal["aux"] == digest(aux/"seal.json") and seal["code"] == code(), "wrong fit")
    pins(fit, seal["files"])
    pins(source, MQ16)
    signals = locked(aux)
    rows, idx, y, folds, _, _ = verify(source)
    verify_split(rows, idx, folds)
    loc = np.flatnonzero([i["part"] == "hand" for i in idx])
    results = {}
    for key in MODELS:
        with np.load(fit/key/"pred.npz", allow_pickle=False) as data:
            pred = dict(data)
        require(np.array_equal(pred["index"], loc), "row drift")
        result = evaluate(pred, y[loc], [rows[i] for i in loc], signals[key][loc], folds[loc])
        anchor = result["arms"]["direct"]
        require(anchor["both"] == {"q4": 255, "q8": 254}[key] and
                anchor["subsets"]["covered"] == {"q4": 143, "q8": 149}[key], "MQ16 anchor")
        result["fit"] = seal["folds"][key]
        results[key] = result
        print(key, result["gate"], {k: v["both"] for k, v in result["arms"].items()})
    dump(out, dict(models=results, inputs=load(aux/"seal.json")["summary"], seed=SEED,
                   code=code(), scorer=digest(Path(__file__)), randomizations=DRAWS,
                   passed=all(r["gate"]["passed"] for r in results.values())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "aux", "fit", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
