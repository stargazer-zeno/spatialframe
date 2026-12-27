"""Score cross-model deployments after checking the entire prediction seal.

python -B scripts/mq70_score.py BASE MQ61 MQ69 NEW
Outputs aggregate results and paired bootstrap sensitivity to NEW/score.
"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require
from mq25_score import sign
from mq61_score import array
from mq69_agent import SEEDS, first, swapped, final
from mq69_replay import COHORTS, MODES, palette
from mq69_score import truth
from mq70_predict import CROSS, OTHER, validate

PARTS = ("hand", "foot", "leg")


def gains(delta):
    return dict(gained=int(sum(delta > 0)), hurt=int(sum(delta < 0)))


def decompose(hits, first_index):
    """Permutation averages in counts. Leave the first stage native if requested."""
    inc = np.zeros(3)
    orders = list(permutations(range(first_index, 3)))
    for order in orders:
        k = "NNN"
        for i in order:
            new = k[:i]+"X"+k[i+1:]
            inc[i] += hits[new]-hits[k]
            k = new
    inc /= len(orders)
    np.testing.assert_allclose(inc.sum(), hits[k]-hits["NNN"], atol=1e-10)
    return inc.tolist()


def draw(group):
    cats, ix = np.unique(group, return_inverse=True)
    n = len(cats)
    w = np.random.default_rng(SEEDS[0]).multinomial(n, np.full(n, 1/n), size=10000)
    return ix, w


def interval(z):
    return (100*np.quantile(z, [.025, .975])).tolist()


def fixed(d, y, part, ix, w):
    def total(v):
        return w @ np.bincount(ix, weights=v, minlength=w.shape[1])

    g = {}
    counts = total(np.ones(len(y)))
    for name in ("R", "KX", "NNN", "C", "K"):
        diff = (d["XXX"] == y)*1.-(d[name] == y)
        g[name] = dict(pp=100*float(diff.mean()), ci=interval(total(diff)/counts),
                       changes=int(sum(d["XXX"] != d[name])), **gains(diff))
        if name == "R" and part is not None:
            by_part, slices = {}, []
            for p in PARTS:
                mask = part == p
                sizes = total(mask)
                require(sizes.min() > 0, "empty part")
                z = total(diff*mask)/sizes
                slices.append(z)
                by_part[p] = dict(pp=100*float(diff[mask].mean()), ci=interval(z),
                                  **gains(diff[mask]))
            g[name]["parts"] = by_part
            g[name]["worst"] = dict(pp=min(r["pp"] for r in by_part.values()),
                                    ci=interval(np.min(slices, axis=0)))
    return g


def take(w, order, count):
    """Take whole or partial duplicate blocks in fixed priority order."""
    q = w[:, order]
    chosen = np.clip(count[:, None]-q.cumsum(1)+q, 0, q)
    return chosen[:, np.argsort(order)]


def reallocate(bank, y, d, params, ix, w):
    """After scoring only. Each resampled batch redoes both decisions.

    Identical copies share scores and tie priority. Unpaired rows contribute to
    the denominator; their predictions cancel. Only the second ranking may
    use the swapped score and only paid direct reads affect the final answer.
    """
    pairs = np.flatnonzero(bank["h"])
    j = palette(bank, "hash")[pairs]
    u, v = (bank["screen"][pairs, k] for k in (j, 1-j))
    m = (u+v)/2
    h = bank["h"][pairs]
    raw = bank["direct"][pairs]
    b1, b2 = np.random.default_rng(SEEDS[0]).random((2, len(pairs)))
    o1 = np.lexsort((b1, -(first(u, j) @ params[:4])))
    o2 = np.lexsort((b2, -(swapped(u, v) @ params[4:10])))
    orule = np.lexsort((b1, abs(u)))
    prefer = final(m, raw) @ params[10:] > 0
    correct = lambda ans: (ans == y[pairs]).astype(int)
    after = correct(sign(m)*h)
    swap_gain = after-correct(sign(u)*h)
    accept_gain = prefer*(correct(sign(raw.mean(1)))-after)
    sizes = np.bincount(ix)
    draws = []
    for block in [np.ones((1, w.shape[1]), int), *np.array_split(w, min(50, len(w)))]:
        copies = block[:, ix[pairs]]
        n = copies.sum(1)
        a, b = n//2, n//8
        s = take(copies, o1, a)
        r = take(copies, orule, a+2*b)
        q = take(s, o2, b)
        gain = (s-r) @ swap_gain + q @ accept_gain
        if not draws:
            for x, k, col in ((s, "XXX", 1), (r, "R", 1), (q, "XXX", 2)):
                np.testing.assert_array_equal(x[0], d[k+"_calls"][pairs, col])
            require(gain[0] == sum(d["XXX"] == y)-sum(d["R"] == y), "rerank baseline")
        draws.append(gain/(block @ sizes))
    return np.concatenate(draws[1:])


def summary(bank, d, info, params, bootstrap):
    y, _, _, part = info
    pair = bank["h"] != 0
    raw = sign(bank["direct"].mean(1))
    p = np.flatnonzero(pair)
    m = np.zeros(len(y))
    m[p] = sign(bank["screen"][p].mean(1))*bank["h"][p]
    arms = {}
    for name, pred in d.items():
        if "_" in name:
            continue
        calls, route = d[name+"_calls"], d[name+"_direct"]
        cost = int(calls.sum(0) @ [1, 1, 2])
        require(cost == (1026 if part is not None else 199), "budget")
        check = calls[:, 2] & pair
        discord = check & (raw != m)
        use = route & pair
        require(not (use & ~discord).any(), "unsupported update")
        delta = ((pred == y)*1.-(m == y))*use
        rec = dict(all=int(sum(pred == y)), inputs=cost, unanswered=int(sum(pred == 0)),
                   checks=int(sum(check)), disagreements=int(sum(discord)), adopted=int(sum(use)),
                   **gains(delta))
        if part is not None:
            rec.update({k: int(sum((part == k) & (pred == y))) for k in PARTS})
        if name in CROSS:
            for suffix in ("never", "always"):
                np.testing.assert_array_equal(calls, d[name[:2]+suffix+"_calls"])
            np.testing.assert_array_equal(pred[~use], d[name[:2]+"never"][~use])
            require(sum(delta) == rec["all"]-sum(d[name[:2]+"never"] == y), "revisions")
        arms[name] = rec
    def overlap(k, l):
        both = (d[k+"_calls"] & d[l+"_calls"])[pair]
        return [int(sum(both[:, i])) for i in (1, 2)]
    hits = {k: arms[k]["all"] for k in CROSS}
    out = dict(arms=arms, overlap={k: overlap("XXX", k) for k in ("NNN", "KX", "C", "R")},
               steps=decompose(hits, 0), fixed_first=decompose(hits, 1),
               distinct=dict(predictions=len({d[k].tobytes() for k in CROSS}),
                             requests=len({d[k+"_calls"].tobytes() for k in CROSS}),
                             paths=len({(d[k+"_calls"].tobytes(), d[k+"_direct"].tobytes())
                                        for k in CROSS})))
    if bootstrap:
        out["gaps"] = fixed(d, y, part, *bootstrap)
        out["rerank_ci"] = interval(reallocate(bank, y, d, params, *bootstrap))
    return out


def gates(q):
    z = q["mirror"]["hash"]
    r = z["gaps"]["R"]
    def ok(tag, mode):
        a = q[tag][mode]["arms"]
        return a["XXX"]["all"] >= a["R"]["all"]
    return dict(fixed=r["ci"][0] > 0, rerank=z["rerank_ci"][0] > 0,
                parts=r["worst"]["pp"] >= 0, controls=all(z["gaps"][k]["pp"] >= 0
                                                          for k in ("K", "C", "NNN")),
                red=ok("mirror", "red"), blue=ok("mirror", "blue"), held=ok("held", "hash"))


def run(base, prior, old, root):
    validate(old, root)
    _, info = truth(base, prior, old)
    samples = {tag: draw(info[tag][1]) for tag in COHORTS}
    models = {}
    for k, other in OTHER.items():
        q = {}
        params = array(old/"fit"/(other+".npz"))["O"].mean(0)
        for tag in COHORTS:
            q[tag] = {}
            bank = array(old/"data"/f"{k}_{tag}.npz")
            for mode in MODES:
                d = array(root/"predictions"/f"{k}_{tag}_{mode}.npz")
                z = summary(bank, d, info[tag], params, samples[tag] if mode == "hash" else None)
                q[tag][mode] = z
                print(k, tag, mode, {a: z["arms"][a]["all"] for a in (*CROSS, "K", "KX", "C", "R")})
        q["gates"] = gates(q)
        q["vs_KX"] = q["mirror"]["hash"]["gaps"]["KX"]["ci"][0] > 0
        print(k, q["gates"], q["vs_KX"])
        models[k] = q
    advance = all(all(q["gates"].values()) for q in models.values())
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=models, advance=advance,
         opd_supported=advance and all(q["vs_KX"] for q in models.values()),
         prediction_seal=digest(root/"predictions/seal.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
