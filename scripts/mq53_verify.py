"""Replay fitted MQ53 heads via SVD and apply frozen readouts to wrong queries.

python -B scripts/mq53_verify.py BASE INPUT FIT SCORE Q4_TRAIN Q8_TRAIN NEW
Supply outer training capture directories. Only the aggregate output is public.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER
from mq46_pairs import compare
from mq53_fit import WIDTH, align, ARMS
from mq53_score import validate, METHODS


def independent(x, y):
    """Primal coefficients of the same trace-normalized linear kernel."""
    u, sigma, vt = np.linalg.svd(x, full_matrices=False)
    ridge = float(sigma @ sigma)/len(x)
    require(ridge > 0 and y.shape == (len(x),), "invalid design")
    return vt.T @ ((u.T @ y)*sigma/(sigma*sigma+ridge))


def replace(x, other, y, group, linked):
    require(len(x) > 0 and x.shape == y.shape == other.shape == group.shape == linked.shape,
            "intervention rows")
    a, b = x == y, other == y
    delta = a.astype(float)-b.astype(float)
    primary = compare(delta, group)
    check = compare(delta, linked)
    return dict(n=len(x), both=int((a & b).sum()), true_only=int((a & ~b).sum()),
                other_only=int((b & ~a).sum()), neither=int((~a & ~b).sum()),
                changed=int((x != other).sum()), pp=primary["pp"], ci=primary["ci"],
                linked_ci=check["ci"], groups=primary["clusters"], linked=check["clusters"])


def check_pairs(public, idx, ids, truth, pred, saved):
    groups = defaultdict(list)
    for i, k in enumerate(ids):
        groups[idx[k]["part"], public[k]["question"], tuple(public[k]["options"])].append(i)
    for name in ("change", "keep"):
        rows = []
        count = 0
        for members in groups.values():
            edges = [(i, j) for i, j in combinations(members, 2)
                     if (truth[i] == truth[j]) == (name == "keep")
                     and public[ids[i]]["sha"] != public[ids[j]]["sha"]
                     and idx[ids[i]]["group"] != idx[ids[j]]["group"]]
            if edges:
                count += len(edges)
                rows.append([np.mean([pred[k][i] == truth[i] and pred[k][j] == truth[j]
                                      for i, j in edges]) for k in METHODS])
        report = saved[name]
        require(count == report["pairs"] and len(rows) == report["n"], "pair population")
        np.testing.assert_allclose(np.mean(rows, axis=0), [report["rates"][k] for k in METHODS],
                                   atol=1e-12, rtol=0)


def audit(key, full, meta, gold, inputs, fit, saved):
    rows, ids, mask, group, linked, xy = align(inputs, key, meta)
    data = full/"run"
    require(digest(data/"seal.json") == load(fit/"seal.json")["captures"][key][1],
            "changed training capture")
    verify(data, load(data/"seal.json")["files"])
    require(load(data/"config.json")["ids"] == ids[mask].tolist(), "id sequence")
    q, n, w, _ = np.load(data/"slots.npy", allow_pickle=False).transpose(1, 0, 2, 3)
    contrast = lambda a: a[:, 1]-a[:, 0]
    designs = dict(response=contrast(q-n), wrong=contrast(w-n), query=contrast(q),
                   null=contrast(n), geometry=contrast(xy))
    with np.load(fit/(key+".npz"), allow_pickle=False) as f:
        pred, h = {k: f[k] for k in METHODS}, f["h"]
        require(np.array_equal(ids, f["ids"]) and np.array_equal(h != 0, mask), "row order")
    heads = load(fit/(key+"_heads.json"))
    y = gold[ids]
    order = h[mask]
    target = y[mask]*order
    fold = meta[2][ids][mask]
    alternate = pred["H"].copy()
    index = np.flatnonzero(mask)
    errors = []
    for j in range(4):
        tr, te = fold != j, fold == j
        for name in ARMS:
            x = designs[name]
            beta = independent(x[tr], target[tr])
            prior = np.asarray(heads[f"f{j}_{name}"]["beta"])
            np.testing.assert_allclose(beta, prior, rtol=1e-7, atol=1e-9)
            errors.append(float(np.max(abs(beta-prior))))
            def classify(values):
                z = values[te] @ beta
                return order[te]*np.where(abs(z) <= 1e-12, 0, np.sign(z))
            require(np.array_equal(classify(x), pred[name][index[te]]), "replay "+name)
            if name == "response":
                alternate[index[te]] = classify(designs["wrong"])
    all_counts = saved["subsets"]["all"]["correct"]
    for k in METHODS:
        require(int(np.sum(pred[k] == y)) == all_counts[k] and
                np.array_equal(pred[k][~mask], pred["H"][~mask]), "prediction totals")
    history = Path(__file__).resolve().parents[1]/"reports/mq50_binding/mirror.json"
    old = load(history)["joint_"+key]["results"]["all"]["scores"]
    require(all(all_counts[k] == old[k]["total"] for k in ("H", "BBh")), "prior totals")
    check_pairs(meta[0], meta[1], ids, y, pred, saved["pairs"])
    missing = np.array([r["match"] == "missing" for r in rows]) & mask
    require(np.array_equal(alternate[missing], pred["response"][missing]), "no missing substitution")
    subs = {"all": np.ones(len(rows), bool), "available": mask,
            "exact": np.array([r["match"] == "exact" for r in rows]) & mask}
    stats = {k: replace(pred["response"][m], alternate[m], y[m], group[m], linked[m])
             for k, m in subs.items()}
    return dict(max_abs_beta=max(errors), fits=len(errors), swap=stats)


def run(base, inputs, fit, score, q4, q8, output):
    validate(fit)
    seal = load(score/"seal.json")
    require(seal["fit"] == digest(fit/"seal.json") and
            seal["score"] == digest(Path(__file__).with_name("mq53_score.py")), "score version")
    verify(score, seal["files"])
    results = load(score/"results.json")["models"]
    meta = plan(base)
    gold = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    out = {}
    for key, full in zip(WIDTH, (q4, q8)):
        out[key] = audit(key, full, meta, gold, inputs, fit, results[key])
        print(key, out[key]["fits"], out[key]["swap"]["all"])
    dump(output, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "inputs", "fit", "score", "q4", "q8", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
