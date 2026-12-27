"""Rebuild transfer policies from earlier score banks after scoring.

python -B scripts/mq70_verify.py BASE MQ61 MQ62 MQ65 MQ69 NEW
Audits all trajectories, fixed intervals and sample rerank draws. Writes verify.json.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require
from mq61_score import array
from mq69_verify import rebuild, audit_one, intervals
from mq69_score import truth
from mq70_predict import OTHER, FIELDS, CROSS, validate
from mq70_score import draw, reallocate, interval


def parameters(name, a, b):
    if name in ("K", "KX"):
        return (a if name == "K" else b)["K"].mean(0)
    if name[1:].isdigit():
        return (a if name[0] == "N" else b)["O"][int(name[1:])-20261227]
    w, x = a["O"].mean(0), b["O"].mean(0)
    if name in ("R", "C"):
        return w
    out = w.copy()
    for i, (start, end) in enumerate(((0, 4), (4, 10), (10, 15))):
        if name[i] == "X":
            out[start:end] = x[start:end]
    if name not in CROSS:
        require(name[2:] in ("always", "never"), "unknown policy")
        out[10:] = 0
        out[10] = 1 if name.endswith("always") else -1
    return out


def audit_reranking(src, groups, p, params, z):
    """Slow explicit duplication, independent sort, paid reads and unpaired rows."""
    y = src["y"]
    ix, w = draw(groups)
    batch = reallocate(src, y, p, params, ix, w)
    np.testing.assert_allclose(z["rerank_ci"], interval(batch), rtol=0, atol=1e-10)
    rows = np.flatnonzero(src["h"])
    j = src["j"][rows]
    u, v = (src["screen"][rows, i] for i in (j, 1-j))
    m, h = (u+v)/2, src["h"][rows]
    raw = src["direct"][rows]
    d = raw.mean(axis=1)
    mag = lambda t: np.tanh(abs(t)/3.)
    x = mag(u)
    a = params
    s1 = a[0]*x+a[1]*x*x+a[2]*j+a[3]*j*x
    s2 = (a[4]*x+a[5]*mag(v)+a[6]*mag(m)+a[7]*mag((u-v)/2)+a[8]*(u*v < 0)
          +a[9]*(abs(u) < abs(v)))
    s3 = (a[10]+a[11]*mag(m)+a[12]*mag(d)+a[13]*mag((raw[:, 0]-raw[:, 1])/2)
          +a[14]*(raw.prod(1) < 0))
    t1, t2 = np.random.default_rng(20261227).uniform(size=(2, len(rows)))
    def answer(t):
        return np.where(abs(t) > 1e-12, np.sign(t), 0)
    ini, swap, direct = answer(u)*h, answer(m)*h, answer(d)
    for i in range(0, 10000, 100):
        copies = np.repeat(np.arange(len(rows)), w[i, ix[rows]])
        n = len(copies)
        keep = sorted(range(n), key=lambda k: (-s1[copies[k]], t1[copies[k]]))[:n//2]
        ask = sorted(keep, key=lambda k: (-s2[copies[k]], t2[copies[k]]))[:n//8]
        ref = sorted(range(n), key=lambda k: (abs(u[copies[k]]), t1[copies[k]]))[:n//2+2*(n//8)]
        native, simple = ini[copies], ini[copies]
        native[keep] = swap[copies[keep]]
        native[ask] = np.where(s3[copies[ask]] > 0, direct[copies[ask]], native[ask])
        simple[ref] = swap[copies[ref]]
        target = y[rows[copies]]
        score = (sum(native == target)-sum(simple == target))/sum(w[i, ix])
        require(abs(score-batch[i]) < 1e-12, "duplicate replay")


def run(base, prior, extra, lower, old, root):
    validate(old, root)
    _, info = truth(base, prior, old)
    results = load(root/"score/results.json")
    require(results["prediction_seal"] == digest(root/"predictions/seal.json"), "seal")
    n, decisions, draws, comparisons = 0, 0, 0, 0
    heads = {}
    for target, other in OTHER.items():
        fits = [array(old/"fit"/(k+".npz")) for k in (target, other)]
        o, k = (fits[0][key].mean(0) for key in ("O", "K"))
        bounds = [float(o[0]+2*o[1]*x+o[3]*j) for j in range(2) for x in range(2)]
        heads[target] = dict(max_first_derivative=max(bounds), palette_offset=float(o[2]),
                             offline_first_max_diff=float(np.max(abs(o[:4]-k[:4]))),
                             offline_last_lower_bound=float(k[10]+np.minimum(0, k[11:]).sum()))
        sources = rebuild(base, prior, extra, lower, target)
        for tag, src in zip(("mirror", "held"), sources):
            y, group, _, _ = info[tag]
            np.testing.assert_array_equal(src["y"], y)
            for mode in ("hash", "red", "blue"):
                p = array(root/"predictions"/f"{target}_{tag}_{mode}.npz")
                z = results["models"][target][tag][mode]
                require(len(z["arms"]) == (26 if mode == "hash" else 20), "arms")
                for name, rec in z["arms"].items():
                    param = parameters(name, *fits)
                    arm = name if name in ("C", "R") else "O"
                    traces = {arm+f: p[name+f] for f in FIELDS}
                    hit, cost = audit_one(src, {"O": param[None]}, traces, arm, mode)
                    require((hit, cost) == (rec["all"], rec["inputs"]), "cost or score")
                    n += 1
                    decisions += len(y)
                if mode == "hash":
                    intervals(dict(p, O=p["XXX"]), y, group, z["gaps"])
                    comparisons += len(z["gaps"])
                    audit_reranking(src, group, p, parameters("XXX", *fits), z)
                    draws += 100
    require(n == 264 and decisions == 95436, "incomplete")
    report = dict(policies=n, decisions=decisions, fixed_intervals=comparisons,
                  explicit_reranked_batches=draws, heads=heads)
    print(report)
    require(not (root/"verify.json").exists(), "existing verification")
    dump(root/"verify.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "extra", "lower", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
