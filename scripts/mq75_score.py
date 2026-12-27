"""Score all MQ75 cross-fitted selectors and measure changes under hand ablation.

python -B scripts/mq75_score.py FEATURES FIT NEW_JSON
Reads local sealed arrays and exports only aggregate counts and paired intervals.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import SEED, read, require
import mq75_fit as model

EPS = 1e-10
CONTROLS = ("B", "P", "I", "S", "G")


def fixed(x):
    center = x[:, :, 1, 0] - x[:, :, 0, 0]
    fraction = x[:, :, 1, 3] - x[:, :, 0, 3]
    rank = np.where(abs(fraction) <= EPS, center, fraction)
    # Maximize total negative distance with an exclusive assignment.
    gap = center[:, 0] - center[:, 1]
    return center, rank, np.stack([gap, -gap], axis=1)


def metrics(logit, y):
    valid = y != 0
    dual = valid[:, 1]
    hit = (y * logit > EPS) & valid
    n = hit.sum(axis=1)
    return dict(all_targets=n, single=n * ~dual, both=(n == 2), neither=(n == 0) & dual,
                ties=((abs(logit) <= EPS) & valid).sum(axis=1))


def effects(x, y, w, predicted):
    scores = np.einsum("ntjd,nd->ntj", x, w)
    logits = scores[:, :, 1] - scores[:, :, 0]
    require(np.allclose(predicted, logits, atol=1e-12, rtol=0), "logit replay")
    dual = y[:, 1] != 0
    raw = []
    gaps = []
    for j in range(2):
        ablated = x[dual].copy()
        ablated[:, :, j, 2:] = 0.
        alt = np.einsum("ntd,nd->nt", ablated[:, :, 1] - ablated[:, :, 0], w[dual])
        change = logits[dual] - alt
        raw.append(abs(change[:, 1] - change[:, 0]))
        own = y[dual] == 2 * j - 1
        gaps.append((change * y[dual])[own] - abs(change[~own]))
    gaps = np.stack(gaps, axis=1)
    selective = gaps > EPS
    joint = selective.all(axis=1)
    correct = (predicted[dual] * y[dual] > EPS).all(axis=1)
    return dict(positive_hands=int(selective.sum()), both_positive=int(joint.sum()),
                positive_and_correct=int((joint & correct).sum()),
                mean_absolute_response_difference=round(float(np.mean(raw)), 6),
                mean_gap=round(float(gaps.mean()), 6))


def contrast(a, b, denom, group, draws):
    def total(values):
        return np.bincount(group, weights=values, minlength=draws.shape[1])
    diff = total(a.astype(int) - b.astype(int))
    pop = total(denom)
    boot = 100 * (draws @ diff) / (draws @ pop)
    return dict(pp=float(100 * diff.sum() / pop.sum()),
                ci95=np.quantile(boot, [.025, .975]).tolist(),
                better_groups=int((diff > 0).sum()), worse_groups=int((diff < 0).sum()),
                wins=int((a > b).sum()), losses=int((a < b).sum()))


def passes(rows):
    return bool(all(rows[c]["both"]["ci95"][0] > 0 and
                    rows[c]["single"]["pp"] >= 0 and rows[c]["all_targets"]["pp"] >= 0
                    for c in CONTROLS))


def run(source, fit, output):
    x, y, group, fold = read(source)
    seal = json.loads((fit / "seal.json").read_bytes())
    require(seal["data"] == digest(source / "seal.json") and
            seal["code"] == digest(Path(model.__file__)) and
            seal["output"] == digest(fit / "fit.npz"), "fit seal")
    with np.load(fit / "fit.npz", allow_pickle=False) as a:
        weights, logits = a["weights"], a["logits"]
    require(weights.shape == (5, 4, 6) and logits.shape == (5, *y.shape), "fit shape")
    c, g, assignment = fixed(x)
    predictions = dict(C=c, G=g, **dict(zip(model.ARMS, logits)))
    dual = y[:, 1] != 0
    den = dict(all_targets=(y != 0).sum(axis=1), single=~dual, both=dual)
    rates = {k: metrics(v, y) for k, v in predictions.items()}
    diag = {arm: effects(x, y, weights[i, fold], logits[i]) for i, arm in enumerate(model.ARMS)}
    both = rates["C"]["both"]
    counts = {k: {name: int(value.sum()) for name, value in r.items()} for k, r in rates.items()}
    rng = np.random.default_rng(SEED)
    draws = np.stack([np.bincount(row, minlength=28) for row in rng.integers(28, size=(10000, 28))])
    require((draws @ np.bincount(group[dual], minlength=28) > 0).all() and
            (draws @ np.bincount(group[~dual], minlength=28) > 0).all(), "empty bootstrap cell")

    def compare(arm, control):
        return {k: contrast(rates[arm][k], rates[control][k], d, group, draws) for k, d in den.items()}

    contrasts = {c: compare("X", c) for c in CONTROLS + ("C",)}
    extra = {c: compare("B", c) for c in ("C", "G")}
    partitions = []
    for k in range(4):
        keep = fold == k
        partitions.append(dict(dual=int(dual[keep].sum()), single=int((~dual[keep]).sum()),
                               both={m: int(a["both"][keep].sum()) for m, a in rates.items()}))
    changes = {arm: dict(
        corrected_center_misses=int((dual & ~both & vals["both"]).sum()),
        lost_center_hits=int((both & ~vals["both"]).sum()))
        for arm, vals in rates.items()}
    summary = dict(seed=SEED, n={k: int(d.sum()) for k, d in den.items()}, folds=partitions,
                   counts=counts, effects=diag, X_minus=contrasts, B_minus=extra, changes=changes,
                   assignment_both=int(metrics(assignment[dual], y[dual])["both"].sum()),
                   advance_X=passes(contrasts))
    dump(output, summary)
    print(counts, summary["assignment_both"], summary["advance_X"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "fit", "output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
