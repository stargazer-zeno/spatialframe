"""Post-score MQ56 diagnostics, no refitting or parameter selection.

python -B scripts/mq56_audit.py BASE ARCHIVE GRID INPUT MQ55 FIT NEW.json
Test signed auxiliary alignment and count shared held-out errors. Training
appearances repeat across folds and are not independent observations.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq16_fit import require
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq46_pairs import compare
from mq56_input import both
from mq56_score import validate
from mq56_heads import split


def interaction(f):
    require(f.ndim == 3 and f.shape[1:] == (2, 2), "condition axes")
    return (f[:, 0, 0]-f[:, 1, 0]-f[:, 0, 1]+f[:, 1, 1])/2


def alignment(v, target, clusters=None):
    signed = sign(v)*target
    out = dict(n=len(v), agree=int((signed > 0).sum()), oppose=int((signed < 0).sum()),
               zero=int((signed == 0).sum()), signed_mean=float(np.mean(v*target)))
    if clusters is not None:
        out["agreement_minus_half"] = compare((signed > 0).astype(float)-.5, clusters)
    return out


def audit(key, d, y, fit):
    mask = d["valid"]
    has = d["match"][mask]
    t = y*d["h"][mask]
    b = np.tanh(d["m"]*.5)
    out = {}
    with np.load(fit/(key+".npz"), allow_pickle=False) as rows, np.load(
            fit/(key+"_weights.npz"), allow_pickle=False) as w:
        require(np.array_equal(rows["ids"], d["ids"]), "order")
        for arm in ("plain", "joint"):
            held, tr_values, tr_labels = np.zeros(len(t)), [], []
            for j in range(4):
                tr, te = split(d, j)
                scores = b+d["x"] @ w[f"{j}_{arm}"]
                np.testing.assert_allclose(scores[te, 0, 0], rows["score_"+arm][te],
                                           atol=1e-10, rtol=0)
                margins = interaction(scores)
                tr_values.extend(margins[tr & has])
                tr_labels.extend(t[tr & has])
                held[te] = margins[te]
            require(len(tr_values) == 3*int(has.sum()), "train appearances")
            out[arm] = dict(training=alignment(np.array(tr_values), np.array(tr_labels)),
                            held=alignment(held[has], t[has], d["linked"][mask][has]))
        out["prior"] = alignment(interaction(b)[has], t[has], d["linked"][mask][has])
        err = {a: rows[a][mask] != y for a in ("joint", "plain", "linear")}
    err.update(BBh=d["BBh"][mask] != y, raw=d["raw"][mask] != y)
    return out, err


def shared(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == bool, "aligned masks")
    return dict(both=int((a & b).sum()), only4=int((a & ~b).sum()), only8=int((~a & b).sum()),
                neither=int((~a & ~b).sum()))


def run(base, archive, grid, inputs, root, fit, output):
    validate(fit)
    data, _ = both(base, archive, grid, inputs, root)
    idx = plan(base)[1]
    truth = labels(idx, ("hand",))+labels(idx, LOWER)
    d = data["q4"]
    mask = d["valid"]
    y = truth[d["ids"][mask]]
    result, errors = {}, {}
    for key, bank in data.items():
        result[key], errors[key] = audit(key, bank, y, fit)
    joint = {k: shared(errors["q4"][k], errors["q8"][k]) for k in errors["q4"]}
    common = np.logical_and.reduce([v for e in errors.values() for v in e.values()])
    part = d["part"][mask]
    all_wrong = {p: int(np.sum(common & (part == p))) for p in ("hand", "foot", "leg")}
    print(joint, all_wrong)
    dump(output, dict(alignment=result, error_overlap=joint, all_wrong_by_part=all_wrong))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "grid", "inputs", "root", "fit", "output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
