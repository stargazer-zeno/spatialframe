"""Score fixed grouping and paired controls for MQ56.

python -B scripts/mq56_score.py BASE INPUT MQ55 FIT NEW.json
Only aggregate results are public. All differences are joint minus control.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq46_pairs import pairs
from mq54_score import intervals
from mq56_input import partition, sealed, PIN, WIDTH
from mq56_fit import identity
from mq56_heads import ARMS

METHODS = (*ARMS, "BBh", "raw")
REQUIRED = ("BBh", "raw", "plain", "shuffle")


def validate(fit):
    seal = load(fit/"seal.json")
    require(seal["archive"] == PIN and seal["version"] == identity() and set(seal["files"]) ==
            {"q4.npz", "q8.npz", "q4_weights.npz", "q8_weights.npz", "cost.json"}, "fit version")
    verify(fit, seal["files"])


def section(pred, y, group, linked, mask):
    require(mask.shape == y.shape == group.shape == linked.shape and mask.any()
            and mask.dtype == bool, "selection")
    hit = {k: (v[mask] == y[mask]).astype(float) for k, v in pred.items()}
    gains = intervals({k: hit["joint"]-hit[k] for k in hit if k != "joint"}, group[mask], linked[mask])
    return dict(n=int(mask.sum()), correct={k: int(v.sum()) for k, v in hit.items()},
                ties={k: int(np.sum(v[mask] == 0)) for k, v in pred.items()}, gaps=gains)


def paired(edges, pred, truth, group, linked):
    a, b, prompt = edges.T
    _, first, inv = np.unique(prompt, return_index=True, return_inverse=True)
    for groups in (group, linked):
        require(np.array_equal(groups[a], groups[b]) and np.array_equal(groups[a], groups[a[first]][inv]),
                "split pair")
    rates = {k: np.bincount(inv, weights=(v[a] == truth[a]) & (v[b] == truth[b]))/np.bincount(inv)
             for k, v in pred.items()}
    gaps = intervals({k: rates["joint"]-v for k, v in rates.items() if k != "joint"},
                     group[a[first]], linked[a[first]])
    return dict(pairs=len(edges), prompts=len(first), rates={k: float(v.mean()) for k, v in rates.items()},
                gaps=gaps)


def passed(shift):
    def positive(k):
        ci = shift["gaps"][k]["ci"]
        return bool(ci and ci[0] > 0)
    hit = shift["correct"]
    return (all(positive(k) for k in REQUIRED) and hit["joint"] > max(hit["question"], hit["position"]))


def run(base, inputs, root, fit, output):
    sealed(root)
    validate(fit)
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    report = {}
    old = load(root/"score/results.json")["models"]
    for key in WIDTH:
        data = partition(meta, inputs, root, key)
        ids, valid, group, linked = (data[k] for k in ("ids", "valid", "group", "linked"))
        y = truth[ids]
        with np.load(root/"score"/(key+".npz"), allow_pickle=False) as prior:
            require(np.array_equal(prior["ids"], ids) and np.array_equal(prior["dy"] != 0, valid), "old ids")
            h = prior["h"]
            pred = dict(BBh=prior["B"][:, 0], raw=prior["raw"][:, 0])
        with np.load(fit/(key+".npz"), allow_pickle=False) as new:
            require(np.array_equal(new["ids"], ids) and np.array_equal(new["h"], h)
                    and np.array_equal(new["valid"], valid), "new ids")
            for k in ARMS:
                pred[k] = new[k]
                require(np.array_equal(pred[k][valid], sign(new["score_"+k])*h[valid]), "pose binding")
        require(all(v.shape == ids.shape and np.isin(v, [-1, 0, 1]).all() and
                    np.array_equal(v[~valid], pred["BBh"][~valid]) for v in pred.values()), "fallback")
        masks = dict(shift=valid, all=np.ones_like(valid))
        masks.update({p: valid & (data["part"] == p) for p in ("hand", "foot", "leg")})
        masks.update({"fold"+str(f): valid & (data["fold"] == f) for f in range(4)})
        parts = {k: section(pred, y, group, linked, m) for k, m in masks.items()}
        for scope in ("all", "shift"):
            expected = old[key]["subsets"][scope]["correct"]
            require(all(parts[scope]["correct"][k] == expected[v][0] for k, v in
                        (("BBh", "B"), ("raw", "raw"))), "baseline replay")
        edges = pairs([meta[0][i] for i in ids], [meta[1][i] for i in ids], y)
        macro = {k: paired(edges[k], pred, y, group, linked) for k in ("change", "keep")}
        report[key] = dict(passed=passed(parts["shift"]), subsets=parts, pairs=macro)
        print(key, report[key]["passed"], parts["shift"]["correct"], parts["all"]["correct"])
    dump(output, dict(models=report, passed=all(r["passed"] for r in report.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "inputs", "root", "fit", "output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
