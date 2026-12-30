"""MQ159 retrospective cost analysis. See reports/mq159_nested/cost.md.

python -B scripts/mq159_cost.py TRAIN16 FULL_INPUTS COLOR_INPUTS FIT158 PIN158 FIT PIN SUMMARY OUT
Approval to observe is determined using only the two existing color responses.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq158_fit import MODELS
from mq158_score import Interval, SEED
from mq159_data import inputs
from mq159_score import evaluate, differences
from mq159_replay import verified


def before_view(colors, folds):
    require(colors.shape == (len(folds), 2) and np.isfinite(colors).all()
            and np.isin(folds, range(4)).all(), "invalid pre-call observations")
    ask = np.sign(colors[:, 0]) != np.sign(colors[:, 1])
    strength = abs(colors.mean(1))
    tie = np.random.default_rng(SEED).permutation(len(folds))
    weak = np.zeros_like(ask)
    prob = np.zeros(len(folds))
    for f in range(4):
        ids = np.flatnonzero(folds == f)
        if not len(ids):
            continue
        k = int(ask[ids].sum())
        weak[ids[np.lexsort((tie[ids], strength[ids]))[:k]]] = True
        prob[ids] = k/len(ids)
    return dict(swap=ask, weak=weak, all=np.ones_like(ask)), prob


def scheduled(allowed, branch):
    require(int(branch.sum()) == len(allowed), "coverage")
    mask = np.zeros_like(branch)
    mask[branch] = allowed
    return mask


def audit(root, full, colors, prior, pin, fit, key, summary, out):
    verified(fit, key, pin)
    y, f, _, panel, pairs, margins, _ = inputs(root, full, colors, prior, pin)
    ids, active, groups, base = (panel[k] for k in ("ids", "active", "groups", "base"))
    # Freeze all call decisions before looking at proposals, fitted gates or ground truth.
    routes = {m: before_view(pairs[m], f[ids][active]) for m in MODELS}
    predictions = {m: evaluate(m, fit, f[ids], active, base[:, j], pairs[m], margins[m])
                   for j, m in enumerate(MODELS)}
    ref = load(summary)
    require(ref["fit"] == key and ref["cost"] == dict(full=574, extra_upper=892), "report")
    truth, ci = y[ids], Interval(groups)
    report = dict(fit=key, main=digest(summary), post_hoc=True, models={}, both_wrong={})
    both = {}
    for j, m in enumerate(MODELS):
        plans, prob = routes[m]
        edits, offer, pool, *_ = predictions[m]
        baseline = base[:, j] == truth
        cases = {}
        for name, ask in plans.items():
            mask = scheduled(ask, active)
            data = dict(calls=int(mask.sum()), upper=574+4*int(mask.sum()),
                        conflicts=int((mask & pool).sum()), methods={})
            for k, switch in edits.items():
                hit = np.where(mask & switch, offer, base[:, j]) == truth
                item = differences(hit, baseline, np.ones_like(mask))
                item["vs_full"] = ci.compare(hit, baseline)
                original = ref["models"][m]["methods"][k]
                for field in ("fixed", "harmed"):
                    item["missed_"+field] = original[field]-item[field]
                    require(item["missed_"+field] >= 0, "new intervention")
                if name == "all":
                    require(original["correct"] == item["correct"]
                            and item["missed_fixed"] == item["missed_harmed"] == 0, "all rows")
                data["methods"][k] = item
                both.setdefault(name, {}).setdefault(k, []).append(hit)
            cases[name] = data
        require(cases["weak"]["calls"] == cases["swap"]["calls"], "cost mismatch")
        gain = (offer == truth).astype(int)-baseline.astype(int)
        report["models"][m] = dict(schedules=cases, random_conflicts=float(prob@pool[active]),
                                    random_net={k: float(prob@(gain*sw)[active])
                                                for k, sw in edits.items()})
        print(m, [(name, d["calls"], d["conflicts"], d["methods"]["body"]["net"])
                  for name, d in cases.items()])
    for name, methods in both.items():
        report["both_wrong"][name] = {k: int((~np.any(v, axis=0)).sum()) for k, v in methods.items()}
    dump(out, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "full", "colors", "prior", "pin", "fit", "key", "summary", "out"):
        ap.add_argument(field, type=str if field in ("key", "pin") else Path)
    audit(**vars(ap.parse_args()))
