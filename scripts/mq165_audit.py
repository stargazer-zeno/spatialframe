"""Recompute MQ165 from the frozen raw scores, then inspect common image pairs.

python -B scripts/mq165_audit.py FOLDER PIN SUMMARY NEW.json
Uses ordered scalar products over pairs and integer shuffles. No QA outcomes.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, MODELS
from mq77_policy import require
from mq150_data import array, same
from mq165_lock import frozen
from mq165_inputs import PANELS

KEYS = ("V", "W", "T", "V-W", "V-T")


def s(x):
    return np.where(x > 1e-12, 1, np.where(x < -1e-12, -1, 0))


def readouts(z, stored):
    h, a, ix = z["h"], z["a"], z["ix"]
    c, w = {}, {}
    for k in ("L", "E", "X", "N", "R"):
        # Recompute by summing offset exponentials within each two-token class.
        v = z[k][:, :, 2:]
        base = v.max(-1, keepdims=True)
        mass = np.exp(v-base).reshape(len(h), 2, 4, 2).sum(-1)
        odds = np.log(mass[:, :, 1::2]/mass[:, :, ::2])
        w[k] = odds[:, :, 0].mean(1)
        c[k] = (odds[:, 0, 1]-odds[:, 1, 1])/2
    v = np.where(h > 0, c["E"]-c["X"], c["X"]-c["E"])/2
    u = np.where(a > 0, c["N"]-c["R"], c["R"]-c["N"])/2
    cols = np.stack([v, u, h*c["L"]], 1)
    np.testing.assert_allclose(z["primary"], cols, rtol=0, atol=1e-12)
    b, m = h*(c["E"]+c["X"]), h*(c["N"]+c["R"])
    odd = w["E"]-w["X"]
    scores = dict(B=b, Z=odd, plus=b+odd, minus=b-odd, even=b+w["E"]+w["X"], M=m,
                  alias=m+h*a*(w["N"]-w["R"]), E=2*h*c["E"], N=2*h*c["N"])
    require(set(stored) == set(scores), "decoders")
    for k, x in scores.items():
        same(s(x/2), stored[k][ix])
        use = z["state"] != 3
        same(stored[k][use], stored["N"][use])
    return z["d"].sum(1)/2, cols, s(c["L"])


def strata(z, direction, extra):
    keys = list(zip(z["topic"], z["h"], direction, extra, strict=True))
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    return [(k[0], members) for k, members in groups.items() if len(members) >= 2]


def terms(d, cols, members):
    return np.array([s(d[i]-d[j])*s(cols[i]-cols[j]) for i, j in combinations(members, 2)])


def reduce_groups(d, cols, groups):
    vals = np.array([terms(d, cols, members).mean(0) for _, members in groups])
    return np.column_stack([vals, vals[:, 0]-vals[:, 1], vals[:, 0]-vals[:, 2]])


def verify(d, cols, groups, stats, stream):
    vals = reduce_groups(d, cols, groups)
    tags = np.array([tag for tag, _ in groups])
    np.testing.assert_allclose(vals.mean(0), [stats["score"][k] for k in KEYS], atol=1e-12)
    unique = sorted(set(tags))
    loo = np.stack([vals[tags != k].mean(0) for k in unique])
    require(stats["topics"] == len(unique) and stats["units"] == len(groups), "unit counts")
    rng = np.random.default_rng([20261230, stream, 1])
    ids = rng.integers(len(unique), size=(10_000, len(unique)))
    counts = np.array([(ids == j).sum(1) for j in range(len(unique))]).T
    weights = counts[:, np.searchsorted(unique, tags)]
    draws = weights @ vals / weights.sum(1)[:, None]
    for j, k in enumerate(KEYS):
        check = stats["deletion"][k]
        np.testing.assert_allclose([loo[:, j].min(), loo[:, j].max()],
                                   [check["low"], check["high"]], atol=1e-12)
        np.testing.assert_allclose(np.percentile(draws[:, j], [2.5, 97.5]),
                                   stats["interval"][k], atol=1e-12)
    rng = np.random.default_rng([20261230, stream, 0])
    null = np.zeros((10_000, 3))
    for _, ix in groups:
        sample = rng.permuted(np.tile(ix, (10_000, 1)), axis=1)
        sums = np.zeros_like(null)
        for i, j in combinations(range(len(ix)), 2):
            sums += s(d[sample[:, i]]-d[sample[:, j]])[:, None]*s(cols[ix[i]]-cols[ix[j]])
        null += sums/(len(ix)*(len(ix)-1)/2)
    null /= len(groups)
    for j, k in enumerate(KEYS[:3]):
        out = stats["null"][k]
        np.testing.assert_allclose(np.percentile(null[:, j], [2.5, 97.5]), out["interval"], atol=1e-12)
        np.testing.assert_allclose(null[:, j].mean(), out["mean"], atol=1e-12)
        same((1+sum(null[:, j] >= vals[:, j].mean()-1e-12))/10_001, out["upper"])


def audit(folder, pin, summary, target):
    frozen(folder, pin)
    prior = load(summary)
    require(prior["pin"] == pin and prior["seed"] == 20261230 and prior["draws"] == 10_000 and
            prior["code"] == digest(Path(__file__).with_name("mq165_score.py")), "score version")
    shared = {}
    for pi, p in enumerate(PANELS):
        data, arrays = [], []
        for j, m in enumerate(MODELS):
            tag = p+"_"+m
            z = array(folder/(tag+".npz"))
            d, x, direction = readouts(z, array(folder/(tag+"_votes.npz")))
            data.append((d, x, direction))
            arrays.append(z)
            for b, (name, extra) in enumerate((("matched", z["h"]), ("fix_alpha", z["a"]))):
                cells = strata(z, direction, extra)
                verify(d, x, cells, prior["panels"][p][m][name], pi*4+j*2+b)
        for k in ("topic", "h", "a", "ix", "sha"):
            same(arrays[0][k], arrays[1][k])
        # Post-hoc: keep only pairs meeting BOTH models' original matching rules.
        cells = strata(arrays[0], data[0][2], data[1][2])
        row = dict(units=len(cells), topics=len(set(k for k, _ in cells)),
                   rows=sum(len(v) for _, v in cells), pairs=sum(len(v)*(len(v)-1)//2 for _, v in cells))
        for m, (d, x, _) in zip(MODELS, data):
            scores = reduce_groups(d, x, cells).mean(0)
            row[m] = dict(zip(KEYS, scores.tolist()))
        shared[p] = row
        print(p, row)
    dump(target, dict(pin=pin, code=digest(Path(__file__)), summary=digest(summary),
                      posthoc_shared=shared, scores=40, null_streams=8, bootstrap_streams=8, votes=36))
    print("verified 40 contrasts, 8 permutation streams, 8 cluster bootstraps and 36 sets of dual-candidate decisions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("summary", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    audit(args.folder, args.pin, args.summary, args.out)
