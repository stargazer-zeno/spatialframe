"""Score frozen MQ72 training decisions, rule ambiguity and stop criteria.

python -B scripts/mq72_score.py BASE MQ61 MQ69 NEW
Consumes sealed policies and training answers after prediction, writes aggregates.
"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq25_score import sign
from mq61_score import array
from mq69_score import truth
from mq72_agent import SEED, groups, normalized, possible
from mq72_observe import PARTS
from mq72_predict import MODELS, ARMS, sealed

CONTROLS = ("R", "H", "W", "S", "M", "F", "D")


def outcome(indices, match, wrong):
    a = match[indices]
    b = wrong[indices]
    if a.all() and b.any() and not b.all():
        return "support"
    if b.all() and a.any() and not a.all():
        return "reverse"
    return "neither"


def distinguish(bank, prog, y):
    p = prog["P"]*bank["h"] == y
    w = prog["W"]*bank["h"] == y
    rows = [i for i in groups(bank, prog) if len(i) >= 2]
    strict, folds, types = Counter(), set(), set()
    ids = dict(support=set(), reverse=set())
    for i in rows:
        k = outcome(i, p, w)
        strict[k] += 1
        if k != "neither":
            require(possible(i, prog), "strict witness")
            ids[k].add(int(bank["group"][i[0]]))
        if k == "support":
            folds.add(int(bank["fold"][i[0]]))
            types.add(str(prog["code"][i[0]]))
    mask = (prog["P"] != 0) & (prog["W"] != 0)
    text = normalized(bank["text"])
    group = bank["group"]
    counts, by_rule, used = Counter(), {}, set()
    for i, j in combinations(np.flatnonzero(mask), 2):
        if (bank["part"][i] != bank["part"][j] or prog["code"][i] != prog["code"][j]
                or text[i] == text[j] or group[i] == group[j] or bank["fold"][i] != bank["fold"][j]):
            continue
        key = bank["part"][i]+"_"+prog["code"][i]
        k = outcome([i, j], p, w)
        counts[k] += 1
        used.update((int(group[i]), int(group[j])))
        by_rule.setdefault(key, Counter())[k] += 1
    return dict(strict=dict(strict), support=len(ids["support"]), reverse=len(ids["reverse"]),
                types=sorted(types), folds=sorted(folds), wide=dict(counts),
                wide_groups=len(used), wide_by_rule={k: dict(v) for k, v in by_rule.items()})


def resample(group):
    names, ix = np.unique(group, return_inverse=True)
    n = len(names)
    require(n == 484, "population")
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=10000)
    size = np.einsum("ij,j->i", w, np.bincount(ix))
    return ix, w, size


def compare(a, b, y, sample):
    ix, w, size = sample
    delta = (a == y)*1.-(b == y)
    z = np.einsum("ij,j->i", w, np.bincount(ix, weights=delta))/size
    return dict(pp=100*float(delta.mean()), ci=(100*np.quantile(z, [.025, .975])).tolist(),
                gain=int(sum(delta > 0)), harm=int(sum(delta < 0)), changed=int(sum(a != b)))


def slices(d, y, good, masks):
    out = {}
    for k, mask in masks.items():
        hit = d["P"] == y
        ref = d["R"] == y
        both_bad, both_good = good
        out[k] = dict(n=int(sum(mask)), P=int(sum(mask & hit)), R=int(sum(mask & ref)),
                      gain=int(sum(mask & hit & ~ref)), harm=int(sum(mask & ref & ~hit)),
                      both_wrong=int(sum(both_bad & mask)), saved=int(sum(both_bad & mask & hit)),
                      spoiled=int(sum(both_good & mask & ~hit)))
    return out


def metrics(d, source, bank, prog, y, sample):
    h = bank["h"]
    pair = np.flatnonzero(h)
    first = sign(source["screen"][pair, source["j"][pair]])*h[pair]
    seen = d["R_calls"][pair, 1]
    np.testing.assert_array_equal(np.where(seen, d["F"][pair], first), d["R"][pair])
    wrong, right = [np.zeros(len(y), bool) for _ in range(2)]
    wrong[pair] = (first != y[pair]) & (d["F"][pair] != y[pair])
    right[pair] = (first == y[pair]) & (d["F"][pair] == y[pair])
    live = prog["P"] != 0
    parts = {k: bank["part"] == k for k in PARTS}
    arms = {}
    for k in (*ARMS, "R", "F", "D"):
        c = d[k+"_calls"]
        pred = d[k]
        cost = int(c.sum(0) @ [1, 1, 2])
        require(cost == {"F": 1136, "D": 1218}.get(k, 1026), "cost")
        if k in ARMS:
            np.testing.assert_array_equal(c, d["R_calls"])
            no = prog[k] == 0
            np.testing.assert_array_equal(pred[no], d["R"][no])
        arms[k] = dict(correct=int(sum(pred == y)), inputs=cost, unanswered=int(sum(pred == 0)),
                       active=int(sum(live & (pred == y))),
                       **{p: int(sum(mask & (pred == y))) for p, mask in parts.items()})
    gaps = {k: compare(d["P"], d[k], y, sample) for k in CONTROLS}
    gaps["M_vs_R"] = compare(d["M"], d["R"], y, sample)
    masks = dict(all=np.ones(len(y), bool), active=live, **parts)
    masks.update({k: live & (prog["code"] == k) for k in np.unique(prog["code"][live])})
    masks.update({f"fold{i}": bank["fold"] == i for i in np.unique(bank["fold"])})
    return dict(arms=arms, gaps=gaps, breakdown=slices(d, y, (wrong, right), masks))


def gates(z, evidence):
    eligible = (evidence["support"] >= 8 and evidence["support"] > evidence["reverse"] and
                len(evidence["types"]) >= 2 and len(evidence["folds"]) >= 3)
    weak = all(m["gaps"]["R"]["pp"] >= 0 for m in z.values())
    fixed = {k: (all(m["gaps"][a]["ci"][0] > 0 for a in ("R", "H", "W")) and
                 all(m["arms"]["P"][p] >= m["arms"]["R"][p] for p in PARTS))
             for k, m in z.items()}
    return dict(eligible=eligible, nonnegative=weak, train=eligible and weak,
                fixed=fixed, advance=all(fixed.values()))


def run(base, prior, old, root):
    sealed(old, root)
    bank = array(root/"observe/bank.npz")
    prog = array(root/"predictions/programs.npz")
    _, info = truth(base, prior, old)
    y, group, _, parts = info["mirror"]
    np.testing.assert_array_equal(group, bank["group"])
    np.testing.assert_array_equal(parts, bank["part"])
    evidence = distinguish(bank, prog, y)
    scope = load(root/"predictions/scope.json")
    require(sum(evidence["strict"].values()) == scope["comparable"], "all strict groups")
    print(evidence)
    sample = resample(group)
    models = {}
    for k in MODELS:
        source = array(old/"data"/f"{k}_mirror.npz")
        d = array(root/"predictions"/(k+".npz"))
        result = metrics(d, source, bank, prog, y, sample)
        models[k] = result
        print(k, {a: r["correct"] for a, r in result["arms"].items()}, result["gaps"]["R"])
        print(k, result["breakdown"]["all"])
    judge = gates(models, evidence)
    print(judge)
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=models, decisions=judge, evidence=evidence,
         predictions=digest(root/"predictions/seal.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
