"""Independent MQ170 checks before and after the single scoring pass.

python -B scripts/mq170_audit.py RUNS BLIND PIN [SCORED SCORE_PIN]
Rebuild rankings from maps and verify totals, intervals, tests and conditional
actions using only the sealed binary mask. No QA references are accessed.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom
from mq77_inputs import seal
from mq77_policy import require
from mq150_data import array, same, run, load
from mq169_compat import MAPS, find


def check_lists(root, blind, pin):
    seal(blind, pin)
    x = array(blind/"features.npz")
    flags = array(blind/"flags.npz")
    path, _ = find(run(root,"79_axis").glob("*_capture"), MAPS)
    measures = []
    for i, j in enumerate(x["map_id"]):
        pair = np.load(path/f"maps/{j}.npy", allow_pickle=False)
        ranges = []
        for plane in pair:
            lo, hi = np.quantile(plane.astype(float), [.05, .95])
            ranges.append(hi-lo if hi > lo else float(plane.max())-float(plane.min()))
        np.testing.assert_allclose(ranges, x["scale"][i], rtol=1e-6, atol=1e-8)
        a, b = x["camera"][i], x["shift_delta"][i]
        margin = min(abs(v)/r for v, r in zip(a, ranges))
        shift = min(np.sign(v)*u/r for v, u, r in zip(a, b, ranges))
        measures.append((margin, shift if x["count"][i] else np.inf, min(abs(a))))

    def rank(i, key):
        return sha256(("MQ170|20261230|"+key+"|"+x["sha"][i]).encode()).digest()

    expected = {"joint":set(np.where(x["old"]*x["new"] <= 0)[0])}
    for j, k in enumerate(("margin", "shift", "raw", "random")):
        ordered = sorted(range(64), key=lambda i: (measures[i][j] if j < 3 else rank(i,"random"),
                                                    rank(i,"tie")))
        expected[k] = set(ordered[:10])
        if j != 2:
            expected[k+"_part"] = set()
            for p, count in (("foot",7), ("leg",3)):
                expected[k+"_part"].update([i for i in ordered if x["part"][i] == p][:count])
    require(set(flags) == set(expected), "strategy set")
    for k, mask in flags.items():
        require(mask.dtype == bool and set(np.flatnonzero(mask)) == expected[k]
                and len(expected[k]) == 10, "selection disagreement")
    print("verified 8 inspection lists on 64 paired maps")
    return x, flags


def enumerate_swaps(pairs):
    """Independent meet-in-the-middle count of feasible sign assignments."""
    def half(items):
        hist = Counter()
        for signs in product((-1, 1), repeat=len(items)):
            hist[tuple(sum(s*v[j] for s, v in zip(signs, items)) for j in (0,1))] += 1
        return hist
    m = len(pairs)//2
    left, right = half(pairs[:m]), half(pairs[m:])
    threshold = abs(sum(x[1] for x in pairs))
    total = tail = 0
    for (u, v), a in left.items():
        for (w, y), b in right.items():
            if u+w == 0:
                total += a*b
                if abs(v+y) >= threshold:
                    tail += a*b
    return total, tail


def check_scores(x, flags, pin, folder, score_pin):
    require(seal(folder, score_pin)["blind"] == pin, "wrong lock")
    r = load(folder/"results.json")
    error = np.load(folder/"error.npy", allow_pickle=False)
    bad = set(np.flatnonzero(error))
    require(len(bad) == 13, "original count")
    picked = {k:set(np.flatnonzero(m)) for k,m in flags.items()}
    joint = picked["joint"]
    found = {k:len(s & bad) for k, s in picked.items()}
    for k, section in r["sections"].items():
        if k == "all":
            scope = set(range(64))
        elif k in ("foot", "leg"):
            scope = set(np.flatnonzero(x["part"] == k))
        elif k.startswith("fold"):
            scope = set(np.flatnonzero(x["fold"] == int(k[-1])))
        else:
            scope = {i for i in joint if (x["new"][i] == 0) == (k == "lost")}
        e = scope & bad
        same([len(scope), len(e)], [section["n"], section["errors"]])
        for name, s in picked.items():
            row = section["rows"][name]
            expected = dict(marked=len(s & scope), found=len(s & e), correct=len((s & scope)-e),
                            kept=len(scope-s), missed=len(e-s), overlap=len(scope & s & joint),
                            shared_errors=len(e & s & joint), joint_only=len((joint & e)-s),
                            other_only=len((s & e)-joint))
            require(row == expected, "section count")
    u = hypergeom.pmf(range(11), 64, 13, 10)
    a = sum(error[x["part"] == "foot"])
    v = np.convolve(hypergeom.pmf(range(8), 50, a, 7), hypergeom.pmf(range(4), 14, 13-a, 3))
    for k, p in (("uniform", u), ("by_part", v)):
        np.testing.assert_allclose(p, r[k]["prob"], atol=1e-14)
        np.testing.assert_allclose([p[found["joint"]:].sum(), p @ np.arange(11)],
                                   [r[k]["ge"], r[k]["mean"]])
    for field in ("source", "group"):
        _, indices = np.unique(x[field], return_inverse=True)
        n = r[field]["n"]
        times = np.random.default_rng(20261230).multinomial(n, [1/n]*n, 10000)[:, indices]
        ps = {}
        for k, keep in dict(flags, original=np.zeros(64, bool)).items():
            w = times[:, ~keep]
            den = w.sum(1)
            risk = r[field]["risk"][k]
            same(sum(den == 0), risk["empty"])
            pct = 100*(w @ error[~keep])[den > 0]/den[den > 0]
            np.testing.assert_allclose(np.quantile(pct, [.025,.975]), risk["ci"])
            if k in ("joint","original"):
                continue
            d = flags["joint"].astype(int)-keep
            gain = d*error
            effect = r[field]["paired"][k]
            np.testing.assert_allclose(np.percentile(100*(times @ gain)/times.sum(1), [2.5,97.5]),
                                       effect["ci"])
            pairs = [(int(d[indices == i].sum()), int(gain[indices == i].sum())) for i in range(n)]
            net = found["joint"]-found[k]
            less = [net-b for _,b in pairs]
            same([net, min(less), max(less)], [effect["net"], *effect["leave_one"]])
            if k in ("margin","shift"):
                total, tail = enumerate_swaps([v for v in pairs if any(v)])
                same([total,tail,tail/total], [effect["configurations"], effect["tail"], effect["p"]])
                ps[k] = tail/total
        for k, p in ps.items():
            same(min(1., max(p, 2*min(ps.values()))), r[field]["paired"][k]["holm"])
    ok = found["joint"] > max(found["margin"], found["shift"], 130/64)
    require(ok == r["gate"] == ("direct" in r), "gate mismatch")
    if ok:
        for k, choice in picked.items():
            row = r["direct"][k]
            for m, initial in enumerate((483,488,476)):
                wins = {i for i in choice if x["direct"][i,m] == x["vote"][i]*(-1 if i in bad else 1)}
                fix, harm = len(wins & bad), len((choice-bad)-wins)
                same([fix,harm,initial+fix-harm], [row[t][m] for t in ("repairs","harms","correct609")])
            same(row["cost"]["inputs"], 594)
    print("verified sealed errors, contrasts, intervals, random controls and gate", ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("blind", type=Path)
    p.add_argument("pin")
    p.add_argument("scored", type=Path, nargs="?")
    p.add_argument("score_pin", nargs="?")
    a = p.parse_args()
    require(bool(a.scored) == bool(a.score_pin), "paired arguments")
    z, f = check_lists(a.root, a.blind, a.pin)
    if a.scored:
        check_scores(z, f, a.pin, a.scored, a.score_pin)
