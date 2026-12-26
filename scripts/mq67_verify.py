"""Independently reconstruct MQ67 from raw words, resampling explicit copies.

python -B scripts/mq67_verify.py BASE MQ54 MQ55 ROOT NEW.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mq8_data import dump
from mq16_fit import load, require
from mq30_data import plan, labels, LOWER
from mq61_score import array


def roc(x, ok):
    # Mann-Whitney form with midranks for ties.
    if ok.all() or not ok.any():
        return np.nan
    sorted_x = np.sort(x)
    v = x[ok]
    ranks = (np.searchsorted(sorted_x, v, "left")+np.searchsorted(sorted_x, v, "right")+1)/2
    n = len(v)
    return (ranks.sum()-n*(n+1)/2)/(n*(len(x)-n))


def replicas(order, values, hit, other, linked):
    _, code = np.unique(linked, return_inverse=True)
    code = code.ravel()
    n = max(code)+1
    freq = np.random.default_rng(20261226).multinomial(n, [1/n]*n, size=10000)
    result = []
    for f in freq:
        w = f[code]
        cap = 3*sum(map(int, w))//4
        per = []
        for k in ("I", "M"):
            ix = np.repeat(order[k], w[order[k]])
            per.append([roc(values[k][ix], hit[ix]), hit[ix[:cap]].mean(),
                        hit[ix[:cap]].sum()+other[ix[cap:]].sum()])
        result.append([*(np.subtract(*per)), per[0][2]-hit[ix].sum()])
    return np.asarray(result)*[100, 100, 1, 1]


def check(k, prev, source, root, truth):
    p = array(root/"predictions"/(k+".npz"))
    old, ref = (array(folder/"score"/(k+".npz")) for folder in (prev, source))
    stats = load(root/"score/results.json")["models"][k]
    path = Path((source/("t"+k[1]+".path")).read_text().strip())/"run/scores.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    ids = p["ids"]
    move = ref["dy"] != 0
    np.testing.assert_array_equal(ids[move], [row["i"] for row in rows])
    use = p["use"]
    require((move[use]).all() and use.sum() == 399, "mask")
    logits = np.array([r["scores"] for r in rows])
    v = np.log(np.exp(logits[..., 8:10]).sum(-1)/np.exp(logits[..., 6:8]).sum(-1))
    x = (v[:, :, [0, 2]]-v[:, :, [1, 3]])*.5
    mat = x.transpose(0, 2, 1).reshape(-1, 4)*ref["h"][move, None]
    np.testing.assert_array_equal(np.sign(mat), ref["raw"][move])
    np.testing.assert_allclose(mat[use[move]], p["matrix"], atol=1e-12, rtol=0)
    a, b, c, d = p["matrix"].T
    src = p["src"]
    part = p["part"]
    require(sorted(src) == list(range(len(src))) and np.all(part == part[src]) and
            not np.any(src == np.arange(len(src))), "permutation")
    r = np.random.default_rng(20261226)
    noise = r.uniform(size=len(a))
    for q in ("hand", "foot", "leg"):
        sub = np.where(part == q)[0]
        r.shuffle(sub)
        np.testing.assert_array_equal(src[sub], np.r_[sub[-1], sub[:-1]])
    s = np.sign(a)
    values = dict(M=s*a, Q=s*(a-b), P=s*(a-c), I=s*(a-b-c+d),
                  Z=s*(a-c-(b-d)[src]), R=noise)
    y = truth[ids]
    base = old["raw"][:, 0].copy()
    base[move] = np.sign(mat[:, 0])
    np.testing.assert_array_equal(base, p["base"])
    other = old["H"][use, 0]
    hit = base[use] == y[use]
    alt = other == y[use]
    for name, cond in (("direct", other), ("B", ref["B"][use, 0])):
        z = base.copy()
        z[use] = cond
        np.testing.assert_array_equal(z, p[name])
    order = {}
    for j, (key, val) in enumerate(values.items()):
        np.testing.assert_allclose(p["scores"][j], val, atol=1e-13, rtol=0)
        idx = np.array(sorted(range(len(val)), key=lambda i: (-val[i], noise[i])))
        order[key] = idx
        np.testing.assert_array_equal(p["ranking"][j], idx)
        z = base.copy()
        z[np.flatnonzero(use)[idx[299:]]] = other[idx[299:]]
        np.testing.assert_array_equal(z, p[key])
        st = stats["stats"][key]
        for field, n in zip(("25", "50", "75", "90", "100"), (99, 199, 299, 359, 399)):
            require(int(sum(hit[idx[:n]])) == st["retained"][field], "retained")
        for field, score in st["auc"].items():
            m = (np.ones_like(hit) if field == "all" else
                 part != "hand" if field == "lower" else part == field)
            np.testing.assert_allclose(roc(val[m], hit[m]), score, atol=1e-13, rtol=0)
    for key, n in stats["correct"].items():
        require(int(sum(p[key] == y)) == n, "all")
    draws = replicas(order, values, hit, alt, p["linked"])
    for i, key in enumerate(("auc", "retained", "route", "route_vs_base")):
        limits = np.nanpercentile(draws[:, i], [2.5, 97.5])
        np.testing.assert_allclose(limits, stats["gaps"][key]["ci"], atol=1e-10, rtol=0)
    return dict(word_margins=int(mat.size), rankings=6, decisions=609*9,
                retention_counts=30, auc=30, intervals=4, draws=len(draws))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "prev", "source", "root", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    idx = plan(args.base)[1]
    y = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {key: check(key, args.prev, args.source, args.root, y) for key in ("q4", "q8")}
    print(result)
    dump(args.out, result)
