"""Rebuild MQ65 from raw logits, left-index metadata and a scalar policy.

python -B scripts/mq65_verify.py BASE CAP RESP CROSS ROOT NEW.json
Independently verify the color mapping, budgets, side decisions, intervals and counts.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from mq8_data import read, dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import DATA, decode, plan
from mq61_score import array


def raw(cap, folder, c):
    by_id = defaultdict(dict)
    for r in read(folder/"logits.jsonl"):
        require(r["view"] not in by_id[r["i"]], "duplicate response")
        by_id[r["i"]][r["view"]] = np.array(r["scores"])
    direct, pairs = [], []
    for i, j, row in zip(range(len(c["ids"])), c["ids"], read(cap/"diagnostics.jsonl"), strict=True):
        rec = by_id[j]
        direct.append(sum(t*(rec[k][1]-rec[k][0]) for k, t in (("choice0", 1), ("choice1", -1)))/2)
        arms = []
        slot = 0
        for branch, name in (("frame", "h"), ("question", "g")):
            side = row["marks"][branch]["middle"].get("left_index")
            require((side is None and c[name][i] == 0) or
                    (side is not None and 1-2*side == c[name][i]), "order")
            if side is None:
                arms.append([0., 0.])
                continue
            values = []
            for j in (0, 1):
                z = rec[f"act{slot}_{j}"][6:]
                exp = np.exp(z-z.max())
                delta = np.log(exp[2:].sum()/exp[:2].sum())
                values.append(delta if side == j else -delta)
            arms.append(values)
            slot += 1
        require(len(rec) == 2*(slot+1), "requests")
        pairs.append(arms)
    return np.asarray(direct), np.asarray(pairs)


def side(v):
    return np.where(np.abs(v) > 1e-12, np.sign(v), 0)


def scalar(method, z, j, h, g, active):
    """Pick the alternative palette by matching the color on the anatomical left."""
    a = z[0, j]
    moved = active and method in "CXTVW"
    if moved:
        if method == "C":
            next_j = j
        elif method == "X":
            next_j = 1-j
        else:
            left = int(h < 0) ^ j
            next_j = (1-left) ^ int(g < 0)
        b = z[1, next_j]
    else:
        b = z[0, 1-j]
    return b if method == "U" or (method == "V" and moved) else (a+b)/2


def intervals(groups, y, p, records):
    tags = sorted(set(groups))
    n = len(tags)
    idx = np.searchsorted(tags, groups)
    weights = np.zeros((10000, n), dtype=np.int16)
    rng = np.random.default_rng(20261226)
    for offset in range(0, 10000, 500):
        ids = rng.choice(n, size=(500, n))
        rows = ids+np.arange(500)[:, None]*n
        weights[offset:offset+500] = np.bincount(rows.ravel(), minlength=500*n).reshape(500, n)
    den = weights @ np.bincount(idx)
    count = 0
    for a, comparisons in records.items():
        for b, v in comparisons.items():
            diff = (p[a] == y).astype(int)-(p[b] == y)
            gains = np.bincount(idx, weights=diff)
            bounds = np.quantile(100*(weights @ gains)/den, [.025, .975])
            np.testing.assert_allclose(bounds, v["ci"], rtol=0, atol=1e-10)
            require(v["gained"] == sum(diff == 1) and v["hurt"] == sum(diff == -1)
                    and v["changed"] == sum(p[a] != p[b]) and v["groups"] == n, "comparison")
            count += 1
    return count


def audit(data, p, z, direct, c, y, mode, hist):
    ids = list(np.flatnonzero(c["h"]))
    j = {i: (int(c["sha"][i], 16) % 2 if mode == "hash" else int(mode == "blue")) for i in ids}
    order = sorted(ids, key=lambda i: (abs(z[i, 0, j[i]]), c["sha"][i]))
    random = ids.copy()
    np.random.default_rng(20261226).shuffle(random)
    o = direct.copy()
    for i in ids:
        o[i] = z[i, 0, j[i]]
    f = np.where(c["h"] == 0, direct, z[:, 0].mean(axis=1))
    bb = hist["BBh"][:, 0]
    base = dict(O=side(o), D=side(direct), F=side(f), H=hist["H"][:, 0], BBh=bb,
                B=np.where(c["h"] == 0, side(direct), bb))
    require(set(p) == set(data["rows"]), "methods")
    for arm, prediction in p.items():
        cost = 487 if arm == "O" else 738
        moved = []
        if arm in base:
            x = base[arm]
        else:
            method, count = arm[0], int(arm[1:])
            x = o.copy()
            cost = 487+count
            for i in (random if method in "ZW" else order)[:count]:
                if c["changed"][i] and method in "CXTVW":
                    moved.append(i)
                x[i] = scalar(method, z[i], j[i], c["h"][i], c["g"][i], c["changed"][i])
            x = side(x)
        np.testing.assert_array_equal(x, prediction)
        ok = x == y
        right = base["F"] == y
        row = [sum(ok), sum(x != base["F"]), cost, sum(ok & ~right), sum(right & ~ok),
               sum(~ok & ~right), sum(x == 0), sum(x != base["O"]), len(moved),
               sum(c["h"][i] != c["g"][i] for i in moved)]
        require(row == data["rows"][arm], "budget or counts")
    for label, hits in data["counts"].items():
        select = dict(dual=c["h"] != 0, fallback=c["h"] == 0, movable=c["changed"],
                      conflict=c["h"]*c["g"] == -1, foot=c["part"] == "foot", leg=c["part"] == "leg")
        mask = select[label]
        require(sum(mask) == hits["n"] and all(sum(mask & (p[k] == y)) == v
                for k, v in hits.items() if k != "n"), "partition")
    return intervals(c["group"], y, p, data["effects"])


def run(base, cap, resp, cross, root, out):
    for name in ("data", "schedule", "predictions", "score"):
        verify(root/name, load(root/name/"seal.json")["files"])
    require(load(root/"score/seal.json")["predictions"] == digest(root/"predictions/seal.json"),
            "decision version")
    c = array(root/"data/common.npz")
    public, idx = plan(base)[:2]
    ids = [idx[i]["id"] for i in c["ids"]]
    with (DATA/"train_gold.jsonl").open("rb") as f:
        gold = decode(f, set(ids))
    y = np.array([gold[i] for i in ids])
    np.testing.assert_array_equal(c["sha"], [public[i]["sha"] for i in c["ids"]])
    result = {}
    for key, records in load(root/"score/results.json")["models"].items():
        direct, z = raw(cap, resp/key, c)
        hist = array(cross/("frame_"+key+".npz"))
        n, tests = 0, 0
        for mode, data in records.items():
            p = array(root/"predictions"/(key+"_"+mode+".npz"))
            tests += audit(data, p, z, direct, c, y, mode, hist)
            n += len(y)*len(p)
        result[key] = dict(decisions=n, intervals=tests, groups=len(set(c["group"])))
        print(key, result[key])
    dump(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cap", "resp", "cross", "root", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
