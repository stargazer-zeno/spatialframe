"""Second implementation of the MQ78 counts using scalar body-color lookup.

python -B scripts/mq78_recount.py MQ57 MQ58 MQ60 D4 D8 M4 M8 ROOT NEW_JSON
Replays HICO raw scores and the sealed MirrorQA signed input margins. Recounts
both assignment directions, paired gains, costs, shared failures and intervals.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from mq8_data import dump, read
from mq61_score import array
from mq77_inputs import MODELS, load
from mq77_recount import scalar
from mq77_policy import require


def s(x):
    return 0 if abs(x) <= 1e-12 else (1 if x > 0 else -1)


def signed(bit):
    return (0 if bit == -1 else 2*bit-1)


def actions(d, i):
    if d["h"][i] == 0:
        p = int(d["single"][i]) or s(sum(d["direct"][i])/2)
    else:
        p = s(sum(d["a"][i])*d["h"][i]/2)
    if not d["changed"][i]:
        return dict.fromkeys(("B", "V", "X0", "X1", "P"), p)
    palette = {}
    for j in range(2):
        for method, pos in (("a", "h"), ("b", "g")):
            left = int(d[pos][i] < 0)
            color_left = j ^ left
            palette[method, color_left] = d[method][i, j] * (-1 if left else 1)
    z = dict(B=p, V=s((palette["b", 0]+palette["b", 1])/2), P=s(sum(palette.values())/4))
    for j in range(2):
        c = j ^ int(d["h"][i] < 0)
        z["X"+str(j)] = s((palette["a", c]+palette["b", 1-c])/2)
    return z


def counts(x, y, t, report):
    keys = ("wrong", "gain", "harm", "ok")
    both = [(a == c, b == c) for a, b, c in zip(x, y, t, strict=True)]
    for j, k in enumerate(keys):
        require(sum(2*a+b == j for a, b in both) == report[k], "cell "+k)
    require(report["n"] == len(x) and report["net"] == report["gain"]-report["harm"]
            and report["before"] == report["ok"]+report["harm"]
            and report["after"] == report["ok"]+report["gain"], "totals")


def resample(diff, tags, report):
    """Compute paired CIs using per-group counts and a streaming resample."""
    pool = sorted(set(tags))
    value = {p: [0, 0] for p in pool}
    for k, v in zip(tags, diff, strict=True):
        value[k][0] += int(v)
        value[k][1] += 1
    sums, sizes = np.array([value[p] for p in pool]).T
    rng = np.random.default_rng(20261227)
    sims = []
    for _ in range(100):
        block = rng.choice(len(pool), (100, len(pool)), replace=True)
        sims.extend(100*np.take(sums, block).sum(1)/np.take(sizes, block).sum(1))
    np.testing.assert_allclose(np.percentile(sims, [2.5, 97.5]), report["ci"], rtol=0., atol=1e-10)


def check_matched(k, old, mid, a, b, report, d, p):
    v = load(old/"blind/views.json")
    ref = load(mid/"geometry/map.json")
    jobs = load(mid/"geometry/jobs.json")
    first, second = [read(x/"scores.jsonl") for x in (a, b)]
    labels = load(old/"score"/(k+".json"))
    reference, auto, target, names, inputs = [], [], [], [], []
    nearer, farther, truth = [], [], []
    for i, r in enumerate(labels):
        anchors = v[i]["points"]
        direct = [scalar(first[i], "option", j) for j in (0, 1)]
        np.testing.assert_allclose(d["direct"][i], direct, atol=1e-10, rtol=0)
        cand = {}
        for name, key, side in (("R", "a", "h"), ("F", "b", "g")):
            link = ref[i]["refs"][name]
            if not link:
                require(not d[side][i], "missing")
                continue
            j, left = link
            require(1-2*left == d[side][i] and j == d["index"][int(name == "F"), i], "index")
            scores = [scalar(second[j], "color", t) for t in (0, 1)]
            np.testing.assert_allclose(d[key][i], scores, atol=1e-10, rtol=0)
            pos = jobs[j]["points"]
            costs = [[math.dist(u, anchors[t ^ z]) for t, u in enumerate(pos)] for z in (0, 1)]
            if abs(sum(costs[0])-sum(costs[1])) <= 1e-12:
                continue
            reverse = int(sum(costs[1]) < sum(costs[0]))
            pred = s(sum(scores)/2)*(1-2*left)
            cand[name] = (pred, left ^ reverse, max(costs[reverse])/math.dist(*anchors))
        require(("R" in cand) == p["valid"][i], "unique pair")
        if "R" not in cand:
            continue
        base, left, error = cand["R"]
        value = s((scalar(first[i], "color", 4)+scalar(first[i], "color", 5))/2)
        repl = value*(1-2*left)
        y = signed(r["side"])
        require(repl == p["given"][i] and base == d["B"][i] and
                abs(error-p["errors"][i, 0]) < 1e-12 and p["y"][i] == y, "matched vote")
        auto.append(base)
        reference.append(repl)
        target.append(y)
        names.append(r["noun"])
        inputs.append([int(base == y), int(repl == y)])
        if "F" in cand and cand["F"][1] == left and d["changed"][i]:
            pair = sorted(cand.values(), key=lambda x: x[2])
            if pair[0][2] != pair[1][2]:
                nearer.append(pair[0][0])
                farther.append(pair[1][0])
                truth.append(y)
    x = report["final"]["matched"]
    counts(auto, reference, target, x)
    counts(farther, nearer, truth, report["within"]["paired"])
    resample([b-a for a, b in inputs], names, x)
    return dict(unique=len(auto), closer=len(nearer), hico_raw=2*len(labels)+2*len(auto)
                +2*int((d["index"] >= 0).sum()))


def run(old, mid, new, captures, root, out):
    results, pred = root/"results", root/"predictions"
    report = load(results/"summary.json")
    target = array(results/"targets.npz")
    checks, totals = {}, {}
    for panel in ("old", "mirror"):
        y = target["y"] if panel == "mirror" else array(results/"q4_matched.npz")["y"]
        summaries = []
        for m, k in enumerate(MODELS):
            d = array(pred/(k+"_"+panel+".npz"))
            if panel == "old":
                checks[k] = check_matched(k, old, mid, captures[m], captures[m+2],
                        report["models"][k]["replacement"], d, array(results/(k+"_matched.npz")))
            rows = [actions(d, i) for i in range(len(y))]
            a = report["models"][k][panel]["all"]
            require(a["calls"] == 2*sum(d["single"] == 0) and
                    a["pooled_calls"] == a["calls"]+2*sum(d["changed"]), "input budget")
            for name in rows[0]:
                values = np.array([row[name] for row in rows])
                np.testing.assert_array_equal(values, d[name])
                if name != "B":
                    counts(d["B"], values, y, a[name])
                    if panel == "mirror" and name in ("X0", "X1"):
                        diff = (values == y).astype(int)-(d["B"] == y).astype(int)
                        resample(diff, target["group"], a[name])
            summaries.append(rows)
        totals[panel] = len(y)*len(rows[0])*len(MODELS)
        miss = sum(all(r[n] != c for r in (x, z) for n in ("B", "V"))
                   for x, z, c in zip(*summaries, y, strict=True))
        require(miss == report[panel]["all"]["both_BV_wrong"], "shared")
    data = load(new/"score/records.json")
    for k in MODELS:
        per = [(r["pred"]["W"] if r["n"] == 2 else r["pred"]["D"] if r["n"] == 0
                else r["pred"]["A"]) == r["y"] for r in data[k]]
        require(sum(per) == report["transfer"]["all"][k] and len(per) == 242, "MQ60 A")
    audit = dict(placement=checks, decisions=totals, paired_intervals=6,
                 held_per_model=242, verified=True)
    dump(out, audit)
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "mid", "new", "captures", "root", "out"):
        cli.add_argument(name, type=Path, nargs=4 if name == "captures" else None)
    run(**vars(cli.parse_args()))
