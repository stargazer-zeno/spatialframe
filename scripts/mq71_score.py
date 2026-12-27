"""Score MQ71 frozen traces against previously exposed training labels.

python -B scripts/mq71_score.py BASE MQ61 MQ69 NEW
Writes per-policy counts, group intervals and the prespecified gates to NEW/score.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require
from mq61_score import array
from mq69_data import KEYS
from mq69_replay import MODES, COHORTS
from mq69_score import truth
from mq71_agent import ARMS, TOOLS
from mq71_data import SEED
from mq71_predict import sealed


def resample(groups):
    ids, ix = np.unique(groups, return_inverse=True)
    n = len(ids)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=10000)
    return ix, weights


def compare(a, b, y, mask, draws):
    ix, w = draws
    delta = (a == y)*1.-(b == y)
    counts = np.bincount(ix, weights=mask)
    size = w @ counts
    hits = w @ np.bincount(ix, weights=delta*mask)
    z = hits[size > 0]/size[size > 0]
    d = delta[mask]
    return dict(pp=float(100*d.mean()), ci=(100*np.quantile(z, [.025, .975])).tolist(),
                draws=len(z), groups=int(sum(counts > 0)), n=int(sum(mask)),
                changed=int(sum(a[mask] != b[mask])), gain=int(sum(d > 0)), harm=int(sum(d < 0)))


def decompose(scores):
    # (R,Q,L,J) are the four cells of a request-list x action-readout design.
    a, b, c, d = (scores[k]["all"] for k in ("R", "Q", "L", "J"))
    return dict(request=((b-a)+(d-c))/2, readout=((c-a)+(d-b))/2)


def summarize(d, info, geom, draws, tag):
    y, group, ref, _ = info
    v = geom["valid"]
    masks = dict(all=np.ones(len(y), bool), covered=v, scope=geom["scope"])
    rec = {}
    for k in ARMS:
        p = d[k]
        calls = d[k+"_calls"]
        inputs = int(calls.sum(0) @ [1, 1, 2])
        expected = (1136 if k == "F" else 1026) if tag == "mirror" else (228 if k == "F" else 199)
        require(inputs == expected and np.isin(p, [-1, 0, 1]).all(), "budget and answers")
        rec[k] = {key: int(sum((p == y) & m)) for key, m in masks.items()}
        rec[k].update(unanswered=int(sum(p == 0)), inputs=inputs,
                      checks=int(calls[v, 1].sum()),
                      added=int(sum(calls[:, 1] & ~d["R_calls"][:, 1])))
    result = dict(scores=rec, attribution=decompose(rec), groups=len(set(group)))
    if draws:
        result["gaps"] = {key: {k: compare(d["J"], d[k], y, m, draws)
                               for k in ("R", "E", "B", "P", "V", "Q", "L", "F")}
                          for key, m in masks.items() if key != "scope"}
        result["tools"] = {k: compare(d["fold"], d[k], y, v, draws)
                           for k in ("height", "confidence", "shuffle", "F")}
    if ref is not None:
        # mq69 truth gives reference ordering from source wrist assignment.
        require(len(ref) == len(y), "identity order")
    return result


def decision(models):
    tool, incremental, checks = {}, {}, {}
    for t in COHORTS:
        ref = models["q4"][t]["hash"]["tools"]
        tool[t] = (ref["shuffle"]["ci"][0] > 0 and
                   all(ref[k]["pp"] > 0 for k in ("height", "confidence")))
    for k, model in models.items():
        def score(tag, mode, arm):
            return model[tag][mode]["scores"][arm]["all"]
        incremental[k] = all(score(t, "hash", "J") > score(t, "hash", "B") for t in COHORTS)
        m = model["mirror"]["hash"]
        checks[k] = dict(intervals=all(m["gaps"]["all"][a]["ci"][0] > 0 for a in ("R", "E", "B")),
                         heads=all(score("mirror", "hash", "J") > score("mirror", "hash", a)
                                   for a in ("Q", "L")),
                         stable=all(score(t, c, "J") >= score(t, c, "R")
                                    for t, c in (("mirror", "red"), ("mirror", "blue"),
                                                 ("held", "hash"))))
    keep = all(tool.values()) and all(incremental.values())
    return dict(tool=tool, incremental=incremental, checks=checks, keep_tool=keep,
                advance=keep and all(all(v.values()) for v in checks.values()))


def run(base, prior, old, root):
    sealed(old, root)
    _, info = truth(base, prior, old)
    models = {k: {} for k in KEYS}
    for t in COHORTS:
        geom = array(root/"geometry"/(t+".npz"))
        draws = resample(info[t][1])
        for k in KEYS:
            models[k][t] = {}
            if t == "held":
                order = array(old/"data"/f"{k}_{t}.npz")["h"]
                np.testing.assert_array_equal(order, info[t][2])
            for mode in MODES:
                d = array(root/"predictions"/f"{k}_{t}_{mode}.npz")
                z = summarize(d, info[t], geom, draws if mode == "hash" else None, t)
                models[k][t][mode] = z
                print(k, t, mode, {a: v["all"] for a, v in z["scores"].items()})
        for arm in TOOLS:
            a, b = (models[k][t]["hash"]["scores"][arm]["covered"] for k in KEYS)
            require(a == b, "shared tool must be backbone independent")
    gates = decision(models)
    print(gates)
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=models, decision=gates,
         predictions=digest(root/"predictions/seal.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "old", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
