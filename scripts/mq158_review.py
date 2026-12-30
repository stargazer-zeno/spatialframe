"""Post-hoc agreement and repair counts on MQ158 training outputs.

python -B scripts/mq158_review.py MQ16 FULL_INPUTS FIT PIN NEW_JSON
See reports/mq158_frame/review.md. No re-fitting or threshold selection.
"""
from pathlib import Path
import argparse
import numpy as np

from mq8_data import dump
from mq158_fit import MODELS, source
from mq158_replay import sealed
from mq158_score import read_full, route, Interval


PAIRS = (("X", "P"), ("native", "body"), ("body", "multi2"),
         ("native", "multi2"), ("multi2", "split2"))


def agree(active, a, b):
    return active & (a == b) & (a != 0)


def counts(m, base_hit):
    return dict(n=int(m.sum()), full_wrong=int((m & ~base_hit).sum()))


def analyze(active, old, a, b, truth, part, ci):
    take = agree(active, a, b)
    pred = route(take, a, old)
    ok, prev = pred == truth, old == truth
    delta = ok.astype(int) - prev.astype(int)
    return ok, dict(agree=counts(take, prev), other=counts(active & ~take, prev),
                    switched=int((pred != old).sum()), correct=int(ok.sum()),
                    changes=ci.compare(ok, prev),
                    delta={str(p): int(delta[part == p].sum()) for p in np.unique(part)})


def main(root, full, fit, pin, out):
    sealed(fit, pin)
    rows, idx, y, folds, _, _ = source(root)
    part = np.array([i["part"] for i in idx])
    ids, base, groups, active = read_full(full, rows, part, folds, y)
    truth = y[ids]
    ci = Interval(groups)
    old = (base[:, :2] != truth[:, None]).all(axis=1)
    results = {}
    for i, model in enumerate(MODELS):
        with np.load(fit/(model+".npz"), allow_pickle=False) as z:
            for a, b in PAIRS:
                result = results.setdefault(a+"+"+b, {})
                hit, result[model] = analyze(active, base[:, i], np.sign(z[a][ids]),
                                             np.sign(z[b][ids]), truth, part[ids], ci)
                if i == 0:
                    result["previous"] = hit
                else:
                    lost = ~(result.pop("previous") | hit)
                    result["both_wrong"] = dict(after=int(lost.sum()), before=int(old.sum()),
                                                new=int((lost & ~old).sum()), fixed=int((~lost & old).sum()))
    dump(out, dict(fit=pin, post_hoc=True, comparisons=results))
    for pair, cases in results.items():
        print(pair, [cases[m]["correct"] for m in MODELS], cases["both_wrong"]["after"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "fit", "pin", "out"):
        ap.add_argument(arg, type=str if arg == "pin" else Path)
    main(**vars(ap.parse_args()))
