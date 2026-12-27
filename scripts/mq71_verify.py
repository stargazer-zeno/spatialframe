"""Recalculate geometry and decisions with scalar indexing after scoring.

python -B scripts/mq71_verify.py BASE MQ8 MQ37_RUN MQ57 MQ60 MQ61 MQ69 NEW
Reads posed training frames, frozen weights, predictions and aggregate scores.
Writes counts of checked decisions, feature vectors and statistics to verify.json.
"""
import argparse
import math
from pathlib import Path
import re

import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq30_data import plan
from mq39_inputs import rows
from mq61_score import array
from mq69_score import truth
from mq71_predict import sealed


def scalar(points, size, order):
    width, height = size
    def one(start):
        chain = points[start:start+4]
        if any(not (0 <= x < width and 0 <= y < height and q >= .5) for x, y, q in chain):
            return None
        coords = [p[:2] for p in chain]
        edges = list(map(math.dist, coords[:-1], coords[1:]))
        if min(edges) <= 0:
            return None
        return np.array([1-math.dist(coords[0], coords[-1])/sum(edges),
                         sum(v[2] for v in chain)/4, -sum(v[1] for v in chain)/(4*height)])
    diffs = []
    for i in range(96, 112, 4):
        left, right = one(i), one(i+21)
        if left is not None and right is not None:
            diffs.append(order*(right-left))
    return len(diffs), np.mean(diffs, axis=0) if len(diffs) >= 2 else np.zeros(3)


def geometry(base, teacher, prior, first, second, source, root):
    cohorts = {}
    with np.load(source/"input/train.npz", allow_pickle=False) as t:
        for j, (tag, folder) in enumerate((("train", first), ("held", second))):
            poses = load(folder/"pose/joints.json")
            views = load(folder/"blind/views.json")
            cohorts[tag] = [(poses[i]["joints"], views[i]["size"], h, True) for i, h in
                            zip(t["row"][t["block"] == j], t["h"][t["block"] == j])]
    pictures = rows(base, teacher, prior, "full")
    public = plan(base)[0]
    with np.load(source/"input/target.npz", allow_pickle=False) as t:
        cohorts["mirror"] = [(pts, im["size"], h, bool(set(re.findall("[a-z]+",
            public[idx]["question"].lower())) & {"hold", "holds", "held", "holding"}))
            for (idx, im, pts, _), h in zip(pictures, t["h"])]
    counted = 0
    for tag, data in cohorts.items():
        g = array(root/"geometry"/(tag+".npz"))
        for i, (points, size, h, test) in enumerate(data):
            n, v = scalar(points, size, h) if h else (0, np.zeros(3))
            require(g["fingers"][i] == n and g["scope"][i] == test and
                    g["valid"][i] == (test and n >= 2), "coverage")
            np.testing.assert_allclose(g["features"][i], v if test else 0, atol=1e-12)
            counted += 1
        require(not g["valid"][len(data):].any(), "non-hand")
    return counted


def recompute(bank, g, fit, arm, mode, d):
    h = bank["h"]
    p = np.flatnonzero(h)
    n = len(p)
    j = bank["j"][p] if mode == "hash" else np.full(n, int(mode == "blue"))
    u = bank["screen"][p, j]
    z = np.random.default_rng(20261227).uniform(size=n)
    v = g["valid"][p]
    w = fit[arm] if arm in ("J", "B", "V", "E") else fit["J"]
    x = g["features"].copy()
    if arm in ("P", "shuffle"):
        x[:, 0] = g["features"][g["perm"], 0]
    obs = np.tanh(x[p]*[10., 10., 5.])
    if arm == "V":
        obs[:] = 0
    if arm == "B":
        obs[:, 0] = 0
    quota = n//2+2*(n//8)
    keep = sorted(range(n), key=lambda i: (abs(u[i]), z[i]))[:quota]
    ask = set(keep)
    if arm in ("J", "Q", "V", "B", "P"):
        def priority(i):
            a = math.tanh(u[i]/3)
            s = -abs(u[i])/3+w[8]*abs(a)
            for b in range(3):
                s += w[b+9]*abs(obs[i, b])+w[b+12]*a*obs[i, b]
            return -s, z[i]
        active = sorted(np.flatnonzero(v), key=priority)
        ask = {i for i in keep if not v[i]} | set(active[:sum(v[keep])])
    if arm == "F":
        ask = set(range(n))
    calls = np.zeros((len(h), 3), bool)
    calls[p, 0] = True
    calls[p[list(ask)], 1] = True
    fb = (h == 0) & (bank["single"] == 0)
    calls[fb, 2] = True
    def direction(r):
        return np.where(abs(r) <= 1e-12, 0., np.sign(r))
    out = bank["single"].copy()
    out[fb] = direction(bank["direct"][fb].mean(1))
    for i, row in enumerate(p):
        m = bank["screen"][row].mean() if i in ask else u[i]
        if v[i] and arm in ("J", "E", "B", "V", "L", "P"):
            a, b, c, e = w[4:8] if i in ask else w[:4]
            f, q, t = obs[i]
            m = (1+a)*m+b*f+c*q+e*t
        if v[i] and arm in ("fold", "confidence", "height", "shuffle"):
            m = x[row, {"fold": 0, "confidence": 1, "height": 2, "shuffle": 0}[arm]]
        out[row] = direction(m)*h[row]
    np.testing.assert_array_equal(calls, d[arm+"_calls"])
    np.testing.assert_array_equal(out, d[arm])
    return int(calls.sum()+sum(fb))


def intervals(z, g, d, y, groups):
    ids = np.unique(groups)
    ix = np.searchsorted(ids, groups)
    n = len(ids)
    hist = np.random.default_rng(20261227).multinomial(n, [1/n]*n, size=10000)
    checked = 0
    for k, mask, rec in (("J", np.ones(len(y), bool), z["gaps"]["all"]),
                         ("J", g["valid"], z["gaps"]["covered"]), ("fold", g["valid"], z["tools"])):
        diffs = np.stack([1.*(d[k][mask] == y[mask])-(d[b][mask] == y[mask]) for b in rec])
        ratios = []
        for block in np.array_split(hist, 50):
            freq = block[:, ix[mask]]
            total = freq.sum(axis=1)
            ok = total > 0
            ratios.append((freq[ok] @ diffs.T)/total[ok, None])
        ci = np.percentile(100*np.concatenate(ratios), [2.5, 97.5], axis=0)
        np.testing.assert_allclose(ci.T, [v["ci"] for v in rec.values()], atol=1e-10)
        checked += len(rec)
    return checked


def run(base, teacher, prior, first, second, source, old, root):
    sealed(old, root)
    z = load(root/"score/results.json")
    require(z["predictions"] == digest(root/"predictions/seal.json"), "score binding")
    n = geometry(base, teacher, prior, first, second, source, root)
    _, info = truth(base, source, old)
    checks = decisions = cis = 0
    for k in ("q4", "q8"):
        fit = array(root/"predictions"/f"{k}_weights.npz")
        for tag in ("held", "mirror"):
            g = array(root/"geometry"/(tag+".npz"))
            bank = array(old/"data"/f"{k}_{tag}.npz")
            y, group = info[tag][:2]
            for mode in ("hash", "red", "blue"):
                stats = z["models"][k][tag][mode]
                d = array(root/"predictions"/f"{k}_{tag}_{mode}.npz")
                for arm, record in stats["scores"].items():
                    cost = recompute(bank, g, fit, arm, mode, d)
                    good = d[arm] == y
                    require(cost == record["inputs"] and sum(good) == record["all"] and
                            sum(good & g["valid"]) == record["covered"], "cost or answers")
                    checks += 1
                    decisions += len(good)
                if mode == "hash":
                    cis += intervals(stats, g, d, y, group)
    require((n, checks, decisions, cis) == (438, 156, 56394, 80), "incomplete audit")
    report = dict(geometry_rows=n, policies=checks, decisions=decisions, intervals=cis)
    print(report)
    require(not (root/"verify.json").exists(), "existing verification")
    dump(root/"verify.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "teacher", "prior", "first", "second", "source", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
