"""Post hoc decomposition of the MQ40 hand readout, with no new fitting.

Usage: python -B scripts/mq40_prior.py MQ16 MQ28 FIT NEW.json
Reads saved training masks, parameters and decisions. Replays both orders.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_data import MODELS
from mq25_fit import input_views
from mq25_score import sign
from mq30_data import labels, plan
from mq34_joint import METHODS
from mq40_fit import code, design
from mq40_split import AXES


def concordance(value, y, f):
    """Within-fold pair-weighted AUC. No cross-fold score comparisons."""
    good, pairs = 0., 0
    for k in np.unique(f):
        pos = value[(y == 1) & (f == k)]
        neg = value[(y == -1) & (f == k)]
        d = pos[:, None]-neg[None, :]
        good += (d > 0).sum()+.5*(d == 0).sum()
        pairs += d.size
    require(pairs > 0, "no pairs")
    return float(good/pairs), pairs


def replay(x, f, y, pool, params, ids):
    """At row i, use only the weight and training-label mean omitting fold i."""
    margins = np.zeros((len(pool), len(ids)))
    prior = np.zeros_like(margins)
    for r, use in enumerate(pool):
        for k in range(4):
            tr, test = use & (f != k), f[ids] == k
            w = params[f"base{r}_omit{k}"]
            mu = y[tr].mean()
            center = x[tr].mean(1).mean(0)
            require(abs(w[-1]+center @ w[:-1]-mu) < 1e-9, "intercept")
            margins[r, test] = (x[ids[test]] @ w[:-1]+w[-1]).mean(1)
            prior[r, test] = mu
    require(np.isfinite(margins).all() and np.isfinite(prior).all(), "nonfinite")
    return margins, prior


def stats(pred, margin, mu, y, f, h):
    require(np.array_equal(pred[:, 0], np.repeat(sign(margin)[:, :, None], 4, axis=2)),
            "H replay")
    auc, n = zip(*(concordance(m, y, f) for m in margin))
    def hit(v):
        return dict(correct=float((sign(v) == y).sum(1).mean()),
                    right=float((sign(v) == 1).sum(1).mean()),
                    ties=float((sign(v) == 0).sum(1).mean()))
    sub = {}
    for key in ("M", "BBh"):
        ok = pred[:, METHODS.index(key)] == y[None, :, None]
        sub[key] = {name: float(ok[:, mask].sum(1).mean()) for name, mask in
                    (("paired", h != 0), ("fallback", h == 0))}
    return dict(raw=hit(margin), centered=hit(margin-mu), auc=float(np.mean(auc)),
                pairs=int(n[0]), train_right=float(.5+.5*mu.mean()), correct=sub)


def run(source, previous, fit, out):
    seal = load(fit/"seal.json")
    require(seal["code"] == code() and seal["models"] == MODELS, "seal")
    verify(fit, seal["files"])
    public, idx, folds, parts = plan(source)
    spec = design(public, idx, folds, parts, previous)
    hand, index, f = (spec[k] for k in ("hand", "index", "folds"))
    with np.load(fit/"masks.npz", allow_pickle=False) as saved:
        require(all(np.array_equal(saved[k], v) for k, v in spec.items()), "design")
    y = labels(idx, ("hand",))[hand]
    results = {}
    for key, model in MODELS.items():
        data = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x = input_views(data, public)[0][hand]
        results[key] = {}
        with np.load(fit/(key+".npz"), allow_pickle=False) as pred:
            for axis in AXES:
                for b in (0, 1):
                    d = axis+str(b)
                    mask = spec[axis][index] == b
                    ids, h = index[mask], spec["h"][mask]
                    with np.load(fit/(key+"_"+d+".npz"), allow_pickle=False) as pars:
                        margin, mu = replay(x, f, y, spec[d], pars, ids)
                    result = dict(n=len(ids), target_right=int((y[ids] == 1).sum()))
                    for c, select in (("XX", slice(0, 1)), ("RR", slice(1, None))):
                        result[c] = stats(pred[d+"_"+c], margin[select], mu[select], y[ids], f[ids], h)
                    results[key][d] = result
                    print(key, d, [(c, round(result[c]["train_right"], 3),
                                    round(result[c]["auc"], 3),
                                    round(result[c]["raw"]["correct"], 2),
                                    round(result[c]["centered"]["correct"], 2))
                                   for c in ("XX", "RR")])
    dump(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
