"""Check MQ68 choices, intervals and paired outcomes via independent enumeration.

python -B scripts/mq68_verify.py BASE MQ67 ROOT NEW.json
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from mq8_data import dump
from mq16_fit import load, require
from mq30_data import plan, labels, LOWER
from mq61_score import array


def enumerate_edges(ids, public, idx, y):
    buckets = {k: defaultdict(list) for k in ("change", "keep")}
    for i, j in combinations(range(len(ids)), 2):
        s, t = ids[i], ids[j]
        if public[s]["sha"] == public[t]["sha"] or idx[s]["group"] == idx[t]["group"]:
            continue
        def prompt(v):
            return idx[v]["part"], public[v]["question"], tuple(public[v]["options"])
        if prompt(s) == prompt(t):
            buckets["change" if y[i] != y[j] else "keep"][prompt(s)].append((i, j))
    return buckets


def replay(folder, root, key, public, idx, truth):
    d, p = (array(f/"predictions"/(key+".npz")) for f in (folder, root))
    z = load(root/"score/results.json")["models"][key]
    sel, ids = d["use"], d["ids"]
    for field in ("ids", "use", "linked", "part"):
        np.testing.assert_array_equal(p[field], d[field])
    grp = d["linked"]
    y = truth[ids]
    src = {}
    for part in set(d["part"]):
        rows = sorted(np.where(d["part"] == part)[0], key=lambda i: (grp[i], i))
        for j, row in enumerate(rows):
            src[row] = rows[(j+len(rows)//2) % len(rows)]
    np.testing.assert_array_equal([src[i] for i in range(len(src))], p["donor"])
    a, b, c, e = d["matrix"].T
    f = dict(A=a, Q=a-b, T=c-e, V=(a+c)*.5, I=(a-b-c+e)*.5,
             U=(a-b+c-e)*.5, Z=(a-b+c[p["donor"]]-e[p["donor"]])*.5)
    f.update(B=d["B"][sel], D=d["direct"][sel])
    edges = enumerate_edges(ids[sel], public, idx, y[sel])
    hits = {}
    for k, score in f.items():
        ans = d["base"].copy()
        ans[sel] = [(1 if v > 1e-12 else -1 if v < -1e-12 else 0) for v in score]
        np.testing.assert_array_equal(ans, p[k])
        require(sum(ans == y) == z["counts"]["all"][k], "whole")
        hit = hits[k] = (ans == y)[sel]
        for name in ("active", "lower", "hand", "foot", "leg"):
            count = sum(int(v) for v, label in zip(hit, d["part"]) if name == "active"
                        or label == name or (name == "lower" and label != "hand"))
            require(count == z["counts"][name][k], "part")
        for label, pairs in edges.items():
            values = [[int(hit[i] and hit[j]) for i, j in bucket] for bucket in pairs.values()]
            s = z["pairs"][label][k]
            require(sum(map(sum, values)) == s["both"], "pair hits")
            np.testing.assert_allclose(np.mean([np.mean(v) for v in values]), s["macro"])
    clusters = sorted(set(grp))
    n = len(clusters)
    w = np.random.default_rng(20261226).multinomial(n, [1/n]*n, size=10000)
    inv = np.array([clusters.index(i) for i in grp])
    for k, target in z["gaps"].items():
        gap = hits["U"].astype(int)-hits[k]
        draws = np.average(np.tile(gap, (len(w), 1)), axis=1, weights=w[:, inv])
        np.testing.assert_allclose(100*np.percentile(draws, [2.5, 97.5]), target["ci"], atol=1e-11)
        require(sum(gap > 0) == target["gained"] and sum(gap < 0) == target["hurt"], "changes")
    return dict(decisions=len(ids)*len(f), counts=len(f)*6, pair_metrics=len(f)*4, intervals=7)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "previous", "root", "out"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    public, idx, _, _ = plan(args.base)
    truth = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {k: replay(args.previous, args.root, k, public, idx, truth) for k in ("q4", "q8")}
    print(result)
    dump(args.out, result)
