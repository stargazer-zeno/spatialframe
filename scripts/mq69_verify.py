"""Independently replay MQ69 from upstream observations and learned coefficients.

python -B scripts/mq69_verify.py BASE MQ61 MQ62 MQ65 ROOT NEW.json
After scoring only. Reports decision checks and exploratory revision diagnostics.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq16_fit import require, load
from mq30_data import labels, LOWER, plan
from mq61_score import array


def ring(z):
    r = np.exp(z[:, :, 6:8]).sum(2)
    b = np.exp(z[:, :, 8:10]).sum(2)
    return np.log(b/r)*[1, -1]


def direct(z):
    return np.column_stack((z[:, 0, 1]-z[:, 0, 0], z[:, 1, 0]-z[:, 1, 1]))


def rebuild(base, prior, extra, lower, k):
    train, hand = (array(prior/"input"/(key+".npz")) for key in ("train", "target"))
    c, bank = (array(lower/"data"/(key+".npz")) for key in ("common", k+"_bank"))
    rows, index, _, _ = plan(base)
    y = labels(index, ("hand",))+labels(index, LOWER)
    h = np.concatenate((hand["h"], c["h"]))
    ids = np.concatenate((hand["ids"], c["ids"]))
    single = np.zeros(len(h))
    single[:240] = np.where(abs(hand["state"]) == 1, hand["state"], 0)
    mq = dict(h=h, screen=np.concatenate((ring(hand[k]), bank["frame"])), single=single,
              direct=np.concatenate((direct(hand[k+"_choice"]), bank["direct"])),
              j=np.array([int(rows[t]["sha"], 16) & 1 for t in ids]), y=y[ids])
    use = train["block"] == 1
    held = dict(h=train["h"][use], single=np.zeros(sum(use)), screen=ring(train[k][use]),
                direct=direct(array(extra/"states"/(k+"_source.npz"))["logits"][use]),
                j=np.array([int(t, 16) & 1 for t in train["sha"][use]]), y=train["y"][use])
    return mq, held


def decision(x):
    return np.sign(np.where(np.abs(x) <= 1e-12, 0., x))


def audit_one(src, w, p, k, mode):
    raw, h, single = (src[f] for f in ("direct", "h", "single"))
    pair = np.flatnonzero(h)
    n = len(pair)
    j = src["j"][pair] if mode == "hash" else np.full(n, int(mode == "blue"))
    u = src["screen"][pair, j]
    v = src["screen"][pair, 1-j]
    m = (u+v)/2
    d = raw.sum(1)/2
    a, b = n//2, n//8
    z = np.random.default_rng(20261227).uniform(size=(2, n))
    mag = lambda x: np.tanh(abs(x)/3)
    learned = k.startswith("seed") or k in ("O", "K", "J", "W", "Y")
    if k.startswith("seed"):
        weights = w["O"][int(k[4:])-20261227]
    else:
        weights = w[k if learned else "O"].mean(0)
    x = mag(u)
    one = weights[0]*x+weights[1]*x**2+weights[2]*j+weights[3]*j*x
    two = (weights[4]*x+weights[5]*mag(v)+weights[6]*mag(m)+weights[7]*mag((u-v)/2)
           +weights[8]*(u*v < 0)+weights[9]*(abs(u) < abs(v)))
    r = raw[pair]
    three = (weights[10]+weights[11]*mag(m)+weights[12]*mag(d[pair])
             +weights[13]*mag((r[:, 0]-r[:, 1])/2)+weights[14]*(r.prod(1) < 0))
    if k in ("R", "Z", "A", "D", "F"):
        a, b = {"F": n, "A": 0, "D": 0}.get(k, a+2*b), 0
    priority = one if learned else (z[0] if k == "Z" else -abs(u))
    swap = sorted(range(n), key=lambda i: (-priority[i], z[0, i]))[:a]
    pri = two if learned else -abs(m)
    ask = sorted(swap, key=lambda i: (-pri[i], z[1, i]))[:b]
    calls = np.zeros((len(h), 3), bool)
    calls[pair, 0] = True
    calls[pair[swap], 1] = True
    fallback = (h == 0) & (single == 0)
    calls[fallback, 2] = True
    calls[pair[ask], 2] = True
    pred = np.where(fallback, decision(d), single)
    pred[pair] = decision(u)*h[pair]
    pred[pair[swap]] = decision(m[swap])*h[pair[swap]]
    used = fallback.copy()
    for i in ask:
        adopt = abs(d[pair[i]]) > abs(m[i]) if k == "C" else three[i] > 0
        if adopt and pred[pair[i]] != decision(d[pair[i]]):
            pred[pair[i]] = decision(d[pair[i]])
            used[pair[i]] = True
    if k == "D":
        calls[:] = [False, False, True]
        used[:] = True
        pred = decision(d)
    for value, field in ((calls, "_calls"), (used, "_direct"), (pred, "")):
        np.testing.assert_array_equal(p[k+field], value)
    return int(sum(pred == src["y"])), int(calls.sum()+calls[:, 2].sum())


def intervals(p, y, group, gaps):
    ids = np.unique(group)
    hist = np.random.default_rng(20261227).multinomial(len(ids), [1/len(ids)]*len(ids), size=10000)
    ix = np.searchsorted(ids, group)
    delta = np.stack([(p["O"] == y)*1.-(p[k] == y) for k in gaps])
    draws = []
    for batch in np.array_split(hist, 40):
        weights = batch[:, ix]
        draws.append((weights @ delta.T)/weights.sum(1)[:, None])
    limits = np.percentile(np.vstack(draws)*100, [2.5, 97.5], axis=0).T
    for key, ci in zip(gaps, limits):
        np.testing.assert_allclose(gaps[key]["ci"], ci, atol=1e-10, rtol=0)


def diagnose(src, p):
    """After scoring, measure information foregone and losses from overriding."""
    y = src["y"]
    pair = src["h"] != 0
    swap = p["O_calls"][:, 1]
    ask = p["O_calls"][:, 2] & pair
    conflict = ask & (p["F"] != p["D"])
    swapped = np.where(swap, p["F"], p["A"])
    def step(x, z):
        return [int(sum((x != y) & (z == y))), int(sum((x == y) & (z != y)))]
    require(not np.any(p["O_direct"] & pair & ~conflict), "unnecessary adoption")
    return dict(swap_only=int(sum(swapped == y)), swap_transition=step(p["A"], swapped),
                vs_R_before_revision=step(p["R"], swapped),
                revisions=step(swapped, p["O"]), all_rechecked_disagreements=int(sum(conflict)),
                possible_improvements=int(sum(conflict & (p["D"] == y))),
                possible_harms=int(sum(conflict & (p["F"] == y))),
                missed_by_query=int(sum(pair & ~ask & (p["D"] == y) & (p["F"] != y))))


def run(base, prior, extra, lower, root, output):
    score = load(root/"score/results.json")["models"]
    training = array(prior/"input/train.npz")
    groups = [array(root/"data/meta.npz")["group"], training["noun"][training["block"] == 1]]
    out = {}
    for key, q in score.items():
        w = array(root/"fit"/(key+".npz"))
        n = costs = checks = 0
        reports = {}
        for tag, src, group in zip(("mirror", "held"), rebuild(base, prior, extra, lower, key), groups):
            for mode in ("hash", "red", "blue"):
                p = array(root/"predictions"/(key+"_"+tag+"_"+mode+".npz"))
                rec = q[tag][mode]
                for k, row in rec["arms"].items():
                    acc, cost = audit_one(src, w, p, k, mode)
                    require((acc, cost) == (row["all"], row["inputs"]), "score or cost")
                    n += len(src["y"])
                    costs += 1
                if mode == "hash":
                    intervals(p, src["y"], group, rec["gaps"])
                    checks += len(rec["gaps"])
                    reports[tag] = diagnose(src, p)
        out[key] = dict(decisions=n, costs=costs, intervals=checks, exploratory=reports)
        print(key, out[key])
    dump(output, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for f in ("base", "prior", "extra", "lower", "root", "output"):
        cli.add_argument(f, type=Path)
    run(**vars(cli.parse_args()))
