"""Evaluate frozen MQ67 rankings on exposed training data with linked resampling.

python -B scripts/mq67_score.py BASE ROOT
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER
from mq61_score import array
import mq67_predict
from mq67_predict import PROTOCOL, PART, SEED, ARM, order

LEVELS = (25, 50, 75, 90, 100)


def weighted(score, rank, hit, direct, weight):
    """Ties contribute half to ROC. Re-rank duplicated rows at each draw's budget."""
    w = weight[:, rank]
    y = hit[rank].astype(int)
    pos = w*y
    neg = w-pos
    start = np.r_[0, np.flatnonzero(np.diff(score[rank]))+1]
    bad = np.add.reduceat(neg, start, axis=1)
    good = np.add.reduceat(pos, start, axis=1)
    below = bad.sum(1)[:, None]-bad.cumsum(1)
    denom = bad.sum(1)*good.sum(1)
    numer = (good*(below+.5*bad)).sum(1)
    auc = np.divide(numer, denom, out=np.full(len(w), np.nan), where=denom > 0)
    cut = w.sum(1)*3//4
    take = np.clip(cut[:, None]-w.cumsum(1)+w, 0, w)
    selected = take @ y
    routed = selected+(w-take) @ direct[rank].astype(int)
    return np.stack((auc, selected/cut, routed))


def auc(score, hit):
    x = score[hit, None]-score[~hit]
    return float(np.mean((x > 0)+.5*(x == 0))) if x.size else None


def paired(bank, hit, direct, draws=10000):
    code = np.unique(bank["linked"], return_inverse=True)[1].ravel()
    n = int(code.max()+1)
    freq = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=draws)
    # Keep rank and score vectors fixed. Each copy of an item stays with its donor cluster.
    out = []
    for block in np.array_split(freq, (draws+249)//250):
        w = np.vstack([np.ones((1, len(hit)), int), block[:, code]]) if not out else block[:, code]
        mi, ii = [weighted(bank["scores"][j], bank["ranking"][j], hit, direct, w)
                  for j in (0, 3)]
        out.append(np.vstack((ii-mi, ii[2]-w @ hit.astype(int))))
    z = np.hstack(out)
    result = {}
    for k, row, scale in zip(("auc", "retained", "route", "route_vs_base"), z, (100, 100, 1, 1)):
        v = row[1:][np.isfinite(row[1:])]
        require(len(v) > 0 and np.isfinite(row[0]), "missing classes")
        result[k] = dict(diff=float(scale*row[0]), ci=(scale*np.quantile(v, [.025, .975])).tolist(),
                         draws=len(v))
    return result


def gate(stats, gaps, totals):
    i, m = stats["I"]["auc"], stats["M"]["auc"]
    ok = all(gaps[k]["ci"][0] > 0 for k in ("auc", "retained")) and all(
        i["all"] > stats[k]["auc"]["all"] for k in "QPZR") and all(
        i[p] is not None and m[p] is not None and i[p] >= m[p] for p in PART)
    expand = ok and min(gaps[k]["ci"][0] for k in ("route", "route_vs_base")) > 0
    return dict(reliable=bool(ok), usable=bool(expand and totals["I"] >= totals["B"]))


def summarize(d, truth):
    use = d["use"]
    y = truth[d["ids"]]
    require(use.shape == y.shape == (609,) and use.sum() == 399 and np.isin(y, [-1, 1]).all(),
            "population")
    hit, direct = ((d[k] == y)[use] for k in ("base", "direct"))
    part = d["part"]
    masks = dict(all=np.ones(len(hit), bool), lower=part != "hand")
    masks.update({p: part == p for p in PART})
    stats = {}
    for k, x, rank in zip(ARM, d["scores"], d["ranking"], strict=True):
        require(np.isfinite(x).all() and np.array_equal(rank, order(x, d["scores"][-1])), "ranking")
        ab = {p: auc(x[m], hit[m]) for p, m in masks.items()}
        keep = {}
        for level in LEVELS:
            cut = len(rank)*level//100
            keep[str(level)] = int(hit[rank[:cut]].sum())
        drop = rank[len(rank)*3//4:]
        require(np.array_equal(d[k][use][drop], d["direct"][use][drop]), "fall back")
        stats[k] = dict(auc=ab, retained=keep, gains=int((direct[drop] & ~hit[drop]).sum()),
                        harms=int((hit[drop] & ~direct[drop]).sum()))
    names = ("base", "B", "direct", *ARM)
    totals = {k: int(sum(d[k] == y)) for k in names}
    missing = {k: int(sum(d[k] == 0)) for k in names}
    gaps = paired(d, hit, direct)
    return dict(correct=totals, missing=missing, outside=int(sum(d["base"][~use] == y[~use])),
                by_part={p: [int(sum(m)), int(sum(hit[m]))] for p, m in masks.items()},
                stats=stats, gaps=gaps, checks=gate(stats, gaps, totals))


def run(base, root):
    src = root/"predictions"
    s = load(src/"seal.json")
    require(s["protocol"] == digest(PROTOCOL) and s["code"] == digest(Path(mq67_predict.__file__)),
            "prediction version")
    verify(src, s["files"])
    idx = plan(base)[1]
    y = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {}
    for k in ("q4", "q8"):
        result[k] = z = summarize(array(src/(k+".npz")), y)
        print(k, z["correct"], z["gaps"], z["checks"])
    cost = {k: 420+399*v+200 for k, v in ARM.items()}
    cost.update(base=1218, direct=1218, B=1218)
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=result, inputs=cost,
         counts={str(j): 399*j//100 for j in LEVELS},
         advance=all(z["checks"]["usable"] for z in result.values())))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), predictions=digest(src/"seal.json"),
                               results=digest(out/"results.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
