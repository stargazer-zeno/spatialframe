"""Score sealed MQ163 HICO training actions with fixed object boxes.

python -B scripts/mq163_score.py RUNS BLIND PIN NEW_JSON
Output is aggregate only, including matched quota and wrist diagnostics.
"""
import argparse
import json
from math import comb
from pathlib import Path
import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import load, MODELS
from mq77_policy import require
from mq128_score import collect, outcome
from mq150_data import run, HICO, same, SIZES
from mq158_score import Interval, REPS
from mq163_lock import frozen, REPORT, PRIOR
from mq163_policy import SEED, CONTROLS, MAIN, METHODS
import mq163_wrists as wrists

OLD = "26e18e3d9e04aaf73549c6acc12ab31bd57f12f1f5b9d2786616c50b433009c4"


def random_quota(change, k):
    """Conditional exact distribution for returns to P inside one conflict pool."""
    require(0 <= k <= len(change) and np.isin(change, (-1, 0, 1)).all(), "random quota")
    good, bad, neutral = (int(sum(change == v)) for v in (1, -1, 0))
    ways = comb(len(change), k)
    dist = {}
    for a in range(min(k, good)+1):
        for b in range(min(bad, k-a)+1):
            if 0 <= k-a-b <= neutral:
                mass = comb(good, a)*comb(bad, b)*comb(neutral, k-a-b)
                dist[a-b] = dist.get(a-b, 0)+mass
    require(sum(dist.values()) == ways, "quota distribution")
    rate = k/max(len(change), 1)
    return dict(k=k, net=rate*(good-bad), fixed=rate*good, harmed=rate*bad,
                distribution={str(i): mass/ways for i, mass in dist.items()})


def effect(ci, v, old):
    z = ci.compare(v, old)
    return dict(fixed=z["fixed"], harmed=z["harmed"], net=z["fixed"]-z["harmed"],
                pp=round(z["delta_pp"], 4), ci=np.round(z["ci_pp"], 4).tolist())


def metric(z, valid, ci, calls, full):
    result = dict(common_miss={k: int((~a.any(axis=1)).sum()) for k, a in valid.items()})
    for j, m in enumerate(MODELS):
        hits = {k: a[:, j] for k, a in valid.items()}
        pool = z["P"][:, j] != z["C"][:, j]
        p, c = hits["P"], hits["C"]
        change = (p.astype(int)-c)[pool]
        require(not np.any(p[pool] & c[pool]), "contradictory answers")
        record = dict(pool=len(change), p_only=int(sum(change > 0)), c_only=int(sum(change < 0)),
                      neither=int(sum(change == 0)), union=int(sum(p | c)), methods={})
        for k, h in hits.items():
            stats = dict(correct=int(sum(h)), vs_C=effect(ci, h, c), vs_P=effect(ci, h, p))
            if k in MAIN and full:
                quota = int(sum(z[k][:, j] != z["C"][:, j]))
                matched = [k+"_"+r for r in CONTROLS]
                require(all(sum(z[r][:, j] != z["C"][:, j]) == quota for r in matched), "quota")
                stats["random"] = random_quota(change, quota)
                stats["versus"] = {r: effect(ci, h, hits[r]) for r in (*matched, "first", "second", "mean")}
            if full:
                cost = calls[m]["calls"]
                extra = cost[k]-cost["C"]
                fixed = stats["vs_C"]["fixed"]
                if k in ("first", "second", "mean", *MAIN):
                    stats.update(extra=extra, per_repair=extra/fixed if fixed else None)
            record["methods"][k] = stats
        result[m] = record
    return result


def summarize(z, y, box, calls, prior, full):
    ci = Interval(z["group"])
    n = len(y)
    require(n == prior["n"] and prior["box"] == int(sum(box)) and
            ci.count == prior["groups"], "old panel")
    r = dict(n=n, groups=ci.count, box=int(sum(box)))
    for name, mask in (("side", np.ones(n, bool)), ("joint", box)):
        valid = {k: (z[k] == y[:, None]) & mask[:, None] for k in METHODS}
        for k, key in (("P", "A"), ("C", "C"), ("X", "X"), ("D", "D")):
            saved = prior["policies"][name][key]
            same(valid[k].sum(0), saved["correct"])
            same(int((~valid[k].any(1)).sum()), saved["both_wrong"])
        r[name] = metric(z, valid, ci, calls, full)
    return r


def score(root, folder, pin, out):
    coverage = frozen(folder, pin)
    prev = load(REPORT.parent/"mq150_trust/results.json", OLD)
    require(prev["predictions"] == PRIOR and prev["models"] == list(MODELS), "MQ150")
    truth = collect(run(root, "128_hico"), HICO, run(root, "90_grounding"))
    result = {}
    for name in SIZES:
        z = array(folder/(name+".npz"))
        rows = truth[name]
        same(z["sha"], [r["sha"] for r, *_ in rows])
        same(z["group"], [r["name"] for r, *_ in rows])
        same(z["P"], [[a[m]["P"] for m in MODELS] for _, a, _, _ in rows])
        y = np.array([t for _, _, _, t in rows])
        box = np.array([outcome(r["boxes"]["P"], b, a[MODELS[0]]["P"], t)[0][0]
                        for r, a, b, t in rows], bool)
        require(np.isin(y, (-1, 1)).all(), "proxy")
        ref, close = wrists.reference(root, name, z, y)
        calls = coverage["panels"][name]["models"]
        section = dict(wrist=wrists.decompose(z, y, ref, close))
        for suffix, ix in (("", np.ones(len(y), bool)), ("_clean", z["clean"])):
            panel = {k: z[k][ix] for k in (*METHODS, "group")}
            info = summarize(panel, y[ix], box[ix], calls, prev["results"][name+suffix], not suffix)
            section["clean" if suffix else "all"] = info
            print(name+suffix, info["n"], "box", info["box"], "joint",
                  {m: [info["joint"][m]["methods"][k]["correct"] for k in
                       ("P", "C", "U", "B", "first", "second", "mean")] for m in MODELS})
        result[name] = section
    report = dict(pin=pin, previous=OLD, evidence_verified=False, panels=result,
                  checks={p.name: digest(p) for p in (Path(__file__), Path(wrists.__file__))},
                  seed=SEED, draws=REPS, models=list(MODELS))
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    score(**vars(cli.parse_args()))
