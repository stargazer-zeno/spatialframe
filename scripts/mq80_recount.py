"""Check MQ80 from raw columns, individual substitutions and augmented least squares.

python -B scripts/mq80_recount.py MQ79 CAPTURE MQ72 FREEZE SCORED NEW_JSON
All inputs are immutable training archives. Only aggregates leave the run directory.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq80_depth import CUES, PARENT
from mq80_score import FROZEN, REFERENCE, PRE


def check(maps, centers):
    """Map sampling columns into the native frame of each depth map."""
    n, h, w = maps.shape
    require(n == 2 and maps.dtype == np.float32 and len(centers) == 2, "maps")
    r = max(1, round(min(h, w) * .01))
    p = [(min(w-1, round(float(x))), min(h-1, round(float(y)))) for x, y in centers]
    xs = [x for x, _ in p]
    ys = [np.arange(max(0, y-r), min(h, y+r+1)) for _, y in p]
    cols = np.arange(w)
    outside = (abs(cols-xs[0]) > 2*r) & (abs(cols-xs[1]) > 2*r)
    other = cols[outside]
    shifts = sorted({round(k*w/8) for k in range(-4, 5) if k and
                     all(r <= x+round(k*w/8) < w-r and outside[x+round(k*w/8)] for x in xs)})

    def windows(dx):
        return [cols[abs(cols-(x+dx)) <= r] for x in xs]

    def difference(indices):
        def median(v, j):
            xx = indices[j] if v == 0 else w-1-indices[j]
            return float(np.median(maps[v][np.ix_(ys[j], xx)]))
        return np.array([median(v, 1) - median(v, 0) for v in (0, 1)])

    def decision(pair):
        return int(min(pair) > 1e-12) - int(max(pair) < -1e-12)

    c = difference(windows(0))
    result = dict(C=decision(c), row=0, local=0, shift=0, count=len(shifts))
    if other.size:
        row = difference((other, other))
        result.update(row=decision(row), local=decision(c-row))
    if shifts:
        result["shift"] = decision(np.median([difference(windows(dx)) for dx in shifts], axis=0))
    return result


def compare(left, right, y, group, row):
    a, b = left == y, right == y
    expect = dict(hits=sum(a), baseline=sum(b), gain=sum(a & ~b), harm=sum(~a & b),
                  net=sum(a)-sum(b), n=len(y), groups=len(set(group)),
                  disagree_groups=len(set(group[left != right])))
    for k, v in expect.items():
        require(row[k] == v, "count " + k)
    if "ci" in row:
        blocks = [np.flatnonzero(group == k) for k in sorted(set(group))]
        n = np.array(list(map(len, blocks)))
        delta = np.array([sum(a[t])-sum(b[t]) for t in blocks])
        pick = np.random.default_rng(20261227).integers(len(n), size=(10000, len(n)))
        pp = delta[pick].sum(1) * 100 / n[pick].sum(1)
        np.testing.assert_allclose(np.percentile(pp, [2.5, 97.5]), row["ci"], atol=1e-11)


def regression(d, live, target, stored, scores):
    x = np.column_stack([d[k][live] for k in ["low", "slope", "head", "span"]])
    y, g = target[live], d["group"][live]
    np.testing.assert_array_equal(stored["ix"], d["ix"][live])
    if len(set(g)) < 2:
        require(not scores, "empty probes")
        return 0
    predictions = {}
    for k in ("C", "shift", "row"):
        design = np.column_stack([x, d[k][live]])
        z = []
        for j, block in enumerate(g):
            m = g != block
            A = np.vstack((design[m], np.eye(5)))
            b = np.r_[y[m], np.zeros(5)]
            w = np.linalg.lstsq(A, b, rcond=None)[0]
            np.testing.assert_allclose(stored[k+"_coef"][j], w, atol=1e-10)
            v = w @ design[j]
            z.append(np.sign(v) if abs(v) > 1e-12 else x[j, 0])
        predictions[k] = np.asarray(z)
        np.testing.assert_array_equal(z, stored[k+"_output"])
        if k != "C":
            compare(predictions["C"], predictions[k], y, g, scores[k])
    return 3*len(y)

def run(root, capture, prior, freeze, scored, out):
    parent = seal(root/"decisions", PARENT)
    seal(root/"data", parent["data"])
    seal(capture, parent["capture"])
    seal(prior/"predictions", PRE)
    seal(freeze, FROZEN)
    score_pin = digest(scored/"seal.json")
    result = seal(scored, score_pin)
    require(result["targets"] == REFERENCE == digest(root/"scored/reference.npz")
            and result["frozen"] == FROZEN and result["prior"] == PRE, "lineage")
    reference = array(root/"scored/reference.npz")
    y, groups = reference["y"], reference["groups"]
    meta = array(root/"data/meta.npz")
    d = array(freeze/"cues.npz")
    rows = load(root/"data/pair.json")
    scores = load(scored/"scores.json")
    for j, p in enumerate(rows):
        z = check(np.load(capture/"maps"/f"{j}.npy", allow_pickle=False), p["centers"])
        dy = p["centers"][1][1]-p["centers"][0][1]
        z.update(low=(dy > 1e-12)-(dy < -1e-12), head=p["head"], ix=p["i"],
                 mult=p["sign"]*meta["h"][p["i"]], group=groups[p["i"]])
        require(all(d[k][j] == v for k,v in z.items()), "recount geometry")
    mask = np.zeros(len(y), bool)
    mask[[p["i"] for p in rows if p["sign"]]] = True
    for k in MODELS:
        baseline = array(prior/"predictions"/(k+".npz"))["M"]
        model = array(scored/(k+".npz"))
        np.testing.assert_array_equal(model["M"], baseline)
        for cue in CUES:
            z = baseline.copy()
            for j,p in enumerate(rows):
                if p["sign"] and d[cue][j]:
                    i = p["i"]
                    z[i] = p["sign"]*d[cue][j]*meta["h"][i]
            np.testing.assert_array_equal(z, model[cue])
            record = scores["deployment"][k][cue]
            compare(z, baseline, y, groups, record["full"])
            compare(z[mask], baseline[mask], y[mask], groups[mask], record["request"])
    target = d["mult"]*y[d["ix"]]
    common = (target*d["C"]*d["low"] != 0)
    live = common & (d["row"] != 0) & (d["shift"] != 0)
    for k, m in [("common", common), ("one", common & d["one"]),
                 ("rare", common & ~d["frequent"]), ("controls", live)]:
        compare(d["C"][m], d["low"][m], target[m], d["group"][m], scores["vs_low"][k])
    for k in ("row", "shift", "head", "local"):
        control = k in ("row", "shift")
        m = live if control else (common & (d[k] != 0))
        compare(d["C"][m], d[k][m], target[m], d["group"][m],
                scores["controls" if control else "extra"][k])
    saved = array(scored/"probes.npz")
    total = regression(d, live, target, saved, scores["probes"])
    flips = saved["flips"]
    bits = d["C"][common] != d["low"][common]
    strata = {}
    for j, i in enumerate(np.flatnonzero(common)):
        key = (d["category"][i],d["part"][i],d["low"][i],abs(d["disp"][i]) > 1/20)
        strata.setdefault(key, []).append(j)
    for block in strata.values():
        require(np.all(flips[:,block].sum(1) == bits[block].sum()), "stratum totals")
    old = d["low"][common]
    new = np.where(flips, -old, old)
    gains = (new == target[common]).sum(1) - sum(old == target[common])
    s = scores["shuffle"]
    require(sum(gains >= s["observed"]) == s["at_least"] and gains.mean() == s["mean"],
            "reallocation counts")
    record = dict(pairs=len(rows), depth_directions=len(rows)*4, full_predictions=12*len(y),
                  readouts=total, paired_intervals=32, permuted_rows=len(flips),
                  strata=len(strata), scored_seal=score_pin)
    dump(out, record)
    print(record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "capture", "prior", "freeze", "scored", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
