"""Check MQ56 against independently constructed thin-SVD regressions.

python -B scripts/mq56_verify.py BASE INPUT MQ55 FIT RESULTS NEW.json
Reads original arrays and held-out scores. Writes aggregate discrepancies only.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq16_fit import require, load
from mq30_data import plan, labels, LOWER
from mq46_pairs import compare
from mq56_input import partition, sealed, WIDTH
from mq56_score import REQUIRED, validate
from mq56_heads import ARMS


def solve(z, r, strength):
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    return vt.T @ ((s/(s*s+strength))*(u.T @ r))


def obs(folder, ids):
    """Directly subtract ordered final states and use four separate probability offsets."""
    states = np.load(folder/"states.npy", mmap_mode="r", allow_pickle=False)
    with (folder/"scores.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    require([r["i"] for r in records] == ids.tolist(), "observation row")
    scores = np.asarray([r["scores"] for r in records])
    views = []
    for q, a in ((0, 0), (1, 0), (0, 2), (1, 2)):
        z = (states[:, q, a].astype(float)-states[:, q, a+1])/2
        p = scores[:, q, a:a+2]
        logp = np.logaddexp.reduce(p[..., 8:10], axis=2)-np.logaddexp.reduce(p[..., 6:8], axis=2)
        b = 2/(1+np.exp((logp[:, 1]-logp[:, 0])/2))-1
        views.append(np.column_stack([z, b]))
    return views


def stack(views, mask, kind, match, perm):
    a, b, c, d = [v[mask] for v in views]
    if kind in ("plain", "linear"):
        if kind == "linear":
            a[:, -1] = 0.
        return a
    aux = (a-c-(b-d))/2
    if kind == "shuffle":
        aux = aux[perm]
    elif kind == "question":
        aux = (a-b)/np.sqrt(2)
    elif kind == "position":
        aux = (a-c)/np.sqrt(2)
    elif kind == "repeat":
        aux = a.copy()
    else:
        require(kind == "joint", "type")
    aux[~match] = a[~match]
    return np.vstack((a, aux))


def verify_model(key, data, truth, root, fit, result):
    valid = data["valid"]
    ids, fold, part, group, linked, match = (data[k][valid] for k in
                                            ("ids", "fold", "part", "group", "linked", "match"))
    folder = Path((root/("t"+key[1]+".path")).read_text().strip())/"run"
    views = obs(folder, ids)
    y = truth[ids]
    with np.load(root/"score"/(key+".npz"), allow_pickle=False) as f:
        h = f["h"][valid]
        preds = dict(BBh=f["B"][valid, 0], raw=f["raw"][valid, 0])
    errors = []
    with np.load(fit/(key+"_weights.npz"), allow_pickle=False) as heads, np.load(
            fit/(key+".npz"), allow_pickle=False) as saved:
        preds.update({k: np.empty(len(ids)) for k in ARMS})
        for j in range(4):
            test, train = fold == j, fold != j
            order = heads[f"{j}_order"]
            keep = match[train]
            require(np.array_equal(np.sort(order), np.arange(len(order))) and
                    np.array_equal(part[train], part[train][order]) and
                    np.array_equal(order[~keep], np.flatnonzero(~keep)) and
                    np.all(group[train][keep] != group[train][order[keep]]), "invalid control")
            regularizer = float(np.linalg.norm(views[0][train, :-1])**2/train.sum())
            for name in ARMS:
                design = stack(views, train, name, keep, order)
                copies = len(design)//int(train.sum())
                target = np.tile(y[train]*h[train], copies)-design[:, -1]
                w = solve(design[:, :-1], target, regularizer*copies)
                r = views[0][test, :-1] @ w
                if name != "linear":
                    r += views[0][test, -1]
                errors.append([float(abs(w-heads[f"{j}_{name}"]).max()),
                               float(abs(r-saved["score_"+name][test]).max())])
                preds[name][test] = np.where(abs(r) <= 1e-12, 0, np.sign(r))*h[test]
        require(all(np.array_equal(preds[k], saved[k][valid]) for k in ARMS), "SVD replay")
    mx = np.max(errors, axis=0)
    require(mx.max() < 1e-8, "numeric divergence")
    primary = result["subsets"]["shift"]
    hit = {k: (v == y).astype(float) for k, v in preds.items()}
    require(all(hit[k].sum() == n for k, n in primary["correct"].items()), "totals")
    for k in REQUIRED:
        delta = hit["joint"]-hit[k]
        check = compare(delta, linked)
        ref = primary["gaps"][k]
        np.testing.assert_allclose([check["pp"], *check["ci"]], [ref["pp"], *ref["ci"]],
                                   rtol=0, atol=1e-10)
    return dict(fits=len(errors), held_decisions=len(ids)*len(ARMS), max_weight_error=float(mx[0]),
                max_margin_error=float(mx[1]), intervals=len(REQUIRED))


def run(base, inputs, root, fit, results, output):
    sealed(root)
    validate(fit)
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    report = load(results)["models"]
    out = {}
    for k in WIDTH:
        out[k] = verify_model(k, partition(meta, inputs, root, k), truth, root, fit, report[k])
        print(k, out[k], flush=True)
    dump(output, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "inputs", "root", "fit", "results", "output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
