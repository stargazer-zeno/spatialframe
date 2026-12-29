"""Estimate the return from 160 segmentation requests in existing training data.

python -B reports/mq151_binding/route.py RUNS TRIAL MASK NEW
Use only geometry for request selection. Score after fixing the request masks.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq125_inputs import cap
from mq127_routes import ROUTES
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats
from mq151_run import version
from robust import PIN
from cost import rebuild

MASK = "c16b251f6da68342645edee43a9e412fbd471187e9a62b65bee0a15c6de6a255"


def quota(folds, allowed):
    idx = {f: np.flatnonzero((folds == f) & allowed) for f in sorted(set(folds))}
    counts = {f: len(a)//2 for f, a in idx.items()}
    rest = 160-sum(counts.values())
    for f in [k for k, a in idx.items() if len(a) % 2][:rest]:
        counts[f] += 1
    require(sum(counts.values()) == 160, "half budget")
    return idx, counts


def context(x, margin):
    moves, a = rank.design(x)
    p, s = x["base"]
    other = moves.index((p, -s))
    return np.r_[a[0]-a[other], margin, np.log1p(len(x["boxes"])), x["scores"][p]]


def ridge(train, y, test):
    sd, mu = train.std(0), train.mean(0)
    sd[sd < 1e-9] = 1
    x = (train-mu)/sd
    coeff = np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@(y-y.mean()))
    return (test-mu)/sd@coeff + y.mean()


def masks(old, geom, refs, plans):
    allowed = np.asarray(cap(plans, 320))
    require(int(sum(allowed)) == 320 and allowed.tolist() == [bool(x["fee"]) for x in old],
            "only pre-mask requests")
    fold = np.asarray([r["fold"] for r in refs[:len(old)]])
    margin = np.asarray([v["margin"] if v["ask"] else 0 for v in plans])
    groups, counts = quota(fold, allowed)
    features = {i: context(geom[i], margin[i]) for i in np.flatnonzero(allowed)}
    chosen = {k: np.zeros(len(old), bool) for k in ("learned", "margin")}
    tie = np.random.default_rng(stats.SEED).random(len(old))
    inner = {}
    for outer, test in groups.items():
        credit = {}
        for hold, ids in groups.items():
            if hold == outer:
                continue
            fit = np.flatnonzero((fold != outer) & (fold != hold))
            head = rank.fit(old, refs, fit)
            for i in ids:
                paid = rank.decide(old[i], head)["J"]
                free = rank.decide(geom[i], head)["J"]
                credit[i] = int(stats.hit(refs[i], paid)[2])-int(stats.hit(refs[i], free)[2])
        train = sorted(credit)
        require(not set(train).intersection(test) and len(train)+len(test) == 320, "contamination")
        y = np.array([credit[i] for i in train])
        values = ridge(np.stack([features[i] for i in train]), y, np.stack([features[i] for i in test]))
        inner[str(outer)] = dict(support=np.bincount(y+1, minlength=3).tolist(), quota=counts[outer])
        for k, cost in (("margin", margin[test]), ("learned", -values)):
            chosen[k][test[np.lexsort((tie[test], cost))[:counts[outer]]]] = True
    require(all(not m[~allowed].any() and sum(m) == 160 for m in chosen.values()), "request counts")
    chosen.update(none=np.zeros(len(old), bool), all=allowed)
    return chosen, inner, groups, counts


def random_reference(groups, counts, free, full, pairs):
    rng = np.random.default_rng(stats.SEED)
    sample = []
    for _ in range(100):
        use = np.zeros((100, len(free)), bool)
        for f, ids in groups.items():
            take = np.argsort(rng.random((100, len(ids))), axis=1)[:, :counts[f]]
            use[np.arange(100)[:, None], ids[take]] = True
        require((use.sum(1) == 160).all(), "sampled cost")
        hits = np.where(use, full, free)
        sample.append(np.column_stack((hits.sum(1), hits[:, pairs].all(2).sum(1))))
    v = np.vstack(sample)
    return dict(mean=v.mean(0).tolist(), interval=np.percentile(v, (2.5, 97.5), axis=0).tolist())


def main(root, trial, mask, out):
    meta = seal(trial/"fit", PIN)
    require(meta["code"] == version() and seal(mask, MASK)["parent"] == PIN, "study identity")
    seal(trial/"inputs", meta["inputs"])
    old = load(trial/"inputs/inputs.json")["visor"]
    refs, pairs = data.visor_truth(root, old)
    geom = rebuild(root)
    folder = data.run(root, "126_pool")/"selected"
    seal(folder, ROUTES)
    plans = [v["plans"]["PT"] for v in load(folder/"routes.json")]
    chosen, inner, groups, counts = masks(old, geom, refs, plans)
    out.mkdir()
    np.savez(out/"requests.npz", **chosen)
    dump(out/"seal.json", dict(geometry=MASK, policy=PIN, code=digest(Path(__file__)),
                               plan=digest(Path(__file__).with_name("budget.md")),
                               files={"requests.npz": digest(out/"requests.npz")}))
    paid, free = load(trial/"fit/answers.json")["visor"], load(mask/"actions.json")["fixed"]
    heads = load(trial/"fit/heads.json")["visor"]
    for i, x in enumerate(old):
        state = heads[str(refs[i]["fold"])]
        require(rank.decide(x, state)["J"] == paid[i]["J"]
                and rank.decide(geom[i], state)["J"] == free[i]["J"]
                and (chosen["all"][i] or paid[i]["J"] == free[i]["J"]), "branch replay")
    singles, both = {}, {}
    pairs = np.asarray(pairs)
    owners = np.array([v["group"] for v in refs])
    for k, seq in data.array(out/"requests.npz").items():
        good = np.zeros(len(refs), bool)
        for i, selected in enumerate(seq):
            action = (paid if selected else free)[i]["J"]
            good[i] = stats.hit(refs[i], action)[2]
        singles[k] = good
        both[k] = good[pairs].all(1)
    require([(int(singles[k].sum()), int(both[k].sum())) for k in ("none", "all")] ==
            [(279, 62), (286, 70)], "endpoint mismatch")
    result = dict(lock=digest(out/"seal.json"), training=inner, outcomes={})
    for k in chosen:
        result["outcomes"][k] = [int(chosen[k].sum()), int(sum(singles[k])), int(sum(both[k]))]
    for k in ("none", "all", "margin"):
        result["learned_vs_"+k] = dict(single=stats.contrast(singles["learned"], singles[k], owners),
                                      pairs=stats.contrast(both["learned"], both[k], owners[pairs[:, 0]]))
    result["random"] = random_reference(groups, counts, singles["none"], singles["all"], pairs)
    dump(out/"budget.json", result)
    print(result["outcomes"], result["random"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "trial", "mask", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.root, a.trial, a.mask, a.out)
