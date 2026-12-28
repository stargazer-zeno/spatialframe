"""Score only the 369 locked training rows including all 118 fallbacks.

python -B scripts/mq115_score.py MQ16 BLIND PIN NEW_JSON
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq101_audit import paired, SEED, REPS
from mq113_score import truth
from mq114_score import draw
import mq115_decode as decoder
from mq115_track import PLAN, strata

CONTRASTS = ("A_P", "A_T", "A_K", "A_GA", "T_P", "T_GT", "P_K", "Q_K", "S_K",
             "X_P", "X_GX", "A_S", "P_V")


def distribution(d, key, arm, y, fixed=False):
    """Probability over uniform choices at the same per-stratum pair count."""
    prior = "P" if fixed else "S"
    pool = ((d["track"] & ~d["question"]) if fixed else (d["question"] | d["track"]))
    keep = d["use_"+arm]
    original = d[key+"_"+prior] == y
    mass = Counter({int(sum(original & d["gap"])): 1})
    change = (d[key+"votes"] == y).astype(int)-original
    free = []
    for label, ix in strata(d, pool):
        n = int(sum(keep[ix]))
        if 0 < n < len(ix):
            free.append(label)
        if not fixed:
            require(sum(d["use_G"+arm][ix]) == n, "cost")
        chunk = draw(change[ix], n)
        tmp = Counter()
        for base, a in mass.items():
            for diff, b in chunk.items():
                tmp[base+diff] += a*b
        mass = tmp
    actual = int(sum((d[key+"_"+arm] == y) & d["gap"]))
    require(actual in mass, "out of support")
    total = sum(mass.values())
    mean = sum(x*n for x, n in mass.items())/total
    return dict(mean=round(mean, 6), actual=actual, eligible_strata=free,
                delta=round(actual-mean, 6), assignments=total,
                p_at_least=round(sum(n for x, n in mass.items() if x >= actual)/total, 7),
                counts={str(x): int(n) for x, n in sorted(mass.items())})


def scopes(d):
    g, q, t = d["gap"], d["question"], d["track"]
    return dict(all=np.ones(len(g), bool), gap=g, foot=d["part"] == "foot", leg=d["part"] == "leg",
                foot_gap=g & (d["part"] == "foot"), leg_gap=g & (d["part"] == "leg"),
                none=g & (d["visible"] == 0), one=d["side"] != 0, close=g & (d["visible"] == 2),
                both=q & t, only_Q=q & ~t, only_T=t & ~q,
                new_kept=d["use_A"] & ~q, old_chosen=q & (d["side"] != 0))


def comparisons(d, y, mask, interval):
    live, group = y[mask], d["group"][mask]
    out = dict(n=len(live), groups=len(set(group)))
    arms = decoder.ARMS
    p = {k: {a: d[k+"_"+a][mask] for a in arms} for k in MODELS}
    out["joint_errors"] = {a: int(sum((p["q4"][a] != live) & (p["q8"][a] != live))) for a in arms}
    for k in MODELS:
        z = p[k]
        counts = {a: int(sum(v == live)) for a, v in z.items()}
        row = dict(correct=counts)
        if interval:
            for item in CONTRASTS:
                a, b = item.split("_")
                row[item] = paired(z[b], z[a], live, group)
            row["direct_fallback"] = paired(z["Q"], z["A_D"], live, group)
        out[k] = row
    return out


def frozen(root, pin):
    meta = seal(root, pin)
    require(meta["code"] == digest(Path(decoder.__file__)) and meta["plan"] == digest(PLAN), "version")
    info = load(root/"support.json")
    require(any(n for k in MODELS for n, _ in info[k]["changes"].values()), "no change")
    return array(root/"decisions.npz")


def run(base, root, pin, out):
    d = frozen(root, pin)
    y = truth(base, d)
    results = dict(seed=SEED, reps=REPS, samples={}, matched={}, legacy={})
    for name, mask in scopes(d).items():
        results["samples"][name] = comparisons(d, y, mask, name in ("all", "gap"))
    for key in MODELS:
        controls = {arm: distribution(d, key, arm, y) for arm in ("A", "T", "X")}
        controls["X_fixed"] = distribution(d, key, "X", y, True)
        results["matched"][key] = controls
        hist = {a: int(sum(d[key+a] == y)) for a in ("D", "F", "M", "K", "Q", "P", "S", "V")}
        hist["F_with_A"] = int(sum(np.where(d["gap"], d[key+"_A"], d[key+"F"]) == y))
        results["legacy"][key] = hist
        print(key, "gap", results["samples"]["gap"][key]["correct"])
        print(key, "all", results["samples"]["all"][key]["correct"])
        print(key, "gap A vs P", results["samples"]["gap"][key]["A_P"])
    dump(out, results)
    print(out.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    run(*vars(cli.parse_args()).values())
