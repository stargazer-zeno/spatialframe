"""Recount four arms from raw outputs, then audit dependence on the prompt.

python -B scripts/mq84_check.py MQ16 MQ58 MQ60 MQ61 MQ82 MQ83 CAPTURE BLIND RESULTS_JSON NEW_JSON
"""
import argparse
import math
from pathlib import Path

import numpy as np
from mq8_data import dump, read, digest
from mq61_score import array
from mq77_inputs import load, MODELS, seal
from mq77_policy import require
from mq83_score import targets
from mq84_views import PROTOCOL, PANELS, ARMS
from mq84_score import PAIRS

NOTE = "633008a1121fac928b180f7b524157bb563baa0ef70e8101090597d91bb70c9e"


def polarity(x):
    return 0 if abs(x) <= 1e-12 else (1 if x > 0 else -1)


def difference(z):
    def mass(a, b):
        return max(a, b)+math.log1p(math.exp(-abs(a-b)))
    return mass(z[8], z[9])-mass(z[6], z[7])


def margins(two):
    x, y = (difference(z) for z in two)
    return (x-y)/2, [polarity(x), polarity(-y)]


def statistics(group, diff, record):
    labels = sorted(set(group))
    buckets = [diff[group == k] for k in labels]
    sizes = np.array(list(map(len, buckets)))
    changes = np.array([int(np.sum(x)) for x in buckets])
    n = len(labels)
    rng = np.random.default_rng(20261227)
    draws = rng.choice(n, (10000, n), replace=True)
    count = np.zeros((10000, n), int)
    np.add.at(count, (np.arange(10000)[:, None], draws), 1)
    samples = 100*(count @ changes)/(count @ sizes)
    cuts = np.percentile(samples, [2.5, 97.5])
    np.testing.assert_allclose(cuts, record["ci"], atol=1e-11, rtol=0)
    require(record["gain"] == int(sum(diff == 1)) and record["harm"] == int(sum(diff == -1))
            and record["net"] == int(diff.sum()), "effects")


def sensitivity(values, hand, answers, y):
    # Slot convention is determined before reading any answer.
    u = (values["E"]+values["X"])/2
    v = (values["E"]-values["X"])*hand/2
    active = (answers["E"] != 0) & (answers["X"] != 0)
    changed = answers["E"] != answers["X"]
    np.testing.assert_array_equal(changed[active], (abs(v) > abs(u))[active])
    same = (answers["E"] == answers["X"]) & (answers["N"] == answers["E"])
    joint = same & (answers["L"] != answers["E"])
    return dict(n=len(y), median_abs_u=float(np.median(abs(u))), median_abs_v=float(np.median(abs(v))),
                flips=int(sum(changed)), unchanged=int(sum(~changed)), active=int(sum(active)),
                all_help=int(sum(joint & (answers["E"] == y))),
                all_harm=int(sum(joint & (answers["L"] == y))),
                neutral_share=int(sum((answers["N"] == answers["E"]) & (answers["E"] != answers["L"]))),
                label_share=int(sum((answers["X"] == answers["E"]) & (answers["E"] != answers["L"]))))


def audit(raw, d, previous, meta, y, report, ref=None):
    h = meta["hand"]
    pair = h != 0
    idx = np.flatnonzero(pair)
    require([r["i"] for r in raw] == idx.tolist(), "row position")
    scores, pred = {}, {}
    for a in ARMS:
        result = previous["direct"].copy()
        lone = abs(meta["state"]) == 1
        result[lone] = meta["state"][lone]
        z, calls = [], []
        for i, rec in zip(idx, raw):
            m, views = margins(rec["arms"][a]["scores"])
            z.append(m)
            calls.append(views)
            result[i] = polarity(m) if h[i] == 1 else -polarity(m)
        np.testing.assert_array_equal(calls, d[a+"_views"])
        np.testing.assert_array_equal(result, d[a])
        pred[a] = result
        scores[a] = np.array(z)
        same = np.array([x == w != 0 for x, w in calls])
        require(int(sum(same & (result[idx] != y[idx]))) == report["agreement"][a]["same_wrong"],
                "consistent mistakes")
        for k, mask in dict(full=np.ones(len(h), bool), pair=pair, rare=h > 0,
                            usual=h < 0, fixed=~pair).items():
            require(int(sum((result == y) & mask)) == report["cells"][k]["correct"][a], "answer")
    masks = {"full": np.ones(len(y), bool)}
    if ref is not None:
        masks.update(matched=ref["ref"] != 0, strict=ref["strict"])
    checks = 0
    for name, mask in masks.items():
        if name == "full":
            cell = report
            outcomes = {k: (v == y).astype(int) for k, v in pred.items()}
        else:
            cell = report["action"][name]
            outcomes = {k: (np.array([polarity(v) for v in scores[k]]) == (ref["ref"]*y)[idx]).astype(int) for k in ARMS}
            for k in ARMS:
                require(sum(outcomes[k][mask[idx]]) == cell["correct"][k], "proxy")
        for k in PAIRS:
            delta = outcomes[k[0]]-outcomes[k[1]]
            statistics(meta["group"][mask], delta[mask if name == "full" else mask[idx]],
                       cell["contrasts"][k])
            checks += 1
    return sensitivity(scores, h[idx], {k: v[idx] for k, v in pred.items()}, y[idx]), checks


def run(base, mid, last, old, prev, archive, cap, blind, scores, out):
    require(digest(PROTOCOL.with_name("sensitivity.md")) == NOTE, "diagnostic")
    cost, result = load(blind/"cost.json"), load(scores)
    seal(blind, result["predictions"])
    gold = targets(base, mid, last, old, archive/"blind")
    report = {}
    total = intervals = 0
    for k in MODELS:
        seal(cap/k, cost[k]["seal"])
        records = read(cap/k/"scores.jsonl")
        for p in PANELS:
            obs = [r for r in records if r["panel"] == p]
            reference = array(prev/f"data/keys/{k}_score.npz") if p == "transfer" else None
            saved = array(blind/f"{p}_{k}.npz")
            old_d = array(archive/f"blind/{p}_{k}.npz")
            meta = array(archive/f"blind/{p}.npz")
            info, checks = audit(obs, saved, old_d, meta, gold[p], result["panels"][p][k], reference)
            report.setdefault(p, {})[k] = info
            intervals += checks
            total += len(obs)*len(ARMS)
            print(p, k, info)
    require(total == 2496 and intervals == 48, "total")
    dump(out, dict(results=digest(scores), note=NOTE, single_views=2*total,
                   paired_decisions=total, intervals=intervals, sensitivity=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=10)
    run(*parser.parse_args().paths)
