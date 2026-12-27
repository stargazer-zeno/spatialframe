"""Verify MQ83 by dynamic counting, then diagnose the predeclared post hoc strata.

python -B scripts/mq83_check.py MQ16 MQ8 MQ57 MQ58 MQ60 MQ61 MQ82 BLIND RESULTS_JSON CHECK_JSON
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import dump, digest, checked
from mq30_data import components, plan
from mq61_score import array
from mq77_inputs import load, seal, MODELS, VIEWS
from mq77_policy import require
from mq83_predict import PANELS, POSE, PROTOCOL
from mq83_score import targets, BLIND

INPUTS = "d7ef75c1db0c7e5c57e22324250aa0ef1dedd980260830eaac94ab891e428d84"
KEYS = "a4173b32379a4dc565803fb3ed1c8024ac1db2c507f83b0b258ba128f3f85a4c"
RESULTS = "c7cd3d99596bc009005193719cda50f22753b82702668348b4ef1c6bcbb6ec43"
NOTE = "532bac76e9ac7a414b397f367523c2286d4050cfc86a7c13467d39c92ac0f434"


def count(need, k):
    """Process one position at a time. Track remaining signs and hits."""
    dp = {(int(k), 0): 1}
    for j, truth in enumerate(need):
        after = Counter()
        for (left, hits), ways in dp.items():
            if left > 0:
                after[left-1, hits+int(truth == 1)] += ways
            if left < len(need)-j:
                after[left, hits+int(truth == -1)] += ways
        dp = after
    return {hits: n for (left, hits), n in dp.items() if left == 0}


def verify_null(report, block, h, a, y, fixed):
    dist = {int(fixed): 1}
    for key in set(block):
        take = block == key
        q = count((a*y)[take], (h[take] > 0).sum())
        out = Counter()
        for x, n in dist.items():
            for offset, m in q.items():
                out[x+offset] += n*m
        dist = out
    n = sum(dist.values())
    old = int(fixed + sum(h*a == y))
    require(report["observed"] == old and int(report["assignments"]) == n, "observed")
    def quantile(k):
        acc = 0
        for x in sorted(dist):
            acc += dist[x]
            if 40*acc >= k*n:
                return x
    require(report["interval"] == [quantile(1), quantile(39)], "interval")
    np.testing.assert_allclose([report[k] for k in ("expected", "unchanged", "equal", "upper")],
        [sum(x*v for x, v in dist.items())/n, 1/n, dist[old]/n,
         sum(v for x, v in dist.items() if x >= old)/n], atol=0, rtol=1e-12)


def audit(row, info, d, y):
    h, state, a = info["hand"], info["state"], d.pop("action")
    dual, single = h != 0, abs(state) == 1
    rest = ~(dual | single)
    np.testing.assert_array_equal(dual, state == 3)
    for name, values in d.items():
        if name == "direct":
            continue
        np.testing.assert_array_equal(values[rest], d["direct"][rest])
        np.testing.assert_array_equal(values[single], state[single])
        if name != "quality":
            axis = {"common": -np.ones_like(h), "reverse": np.ones_like(h)}.get(name, info.get(name))
            z = np.where(axis == 1, a, -a)
            np.testing.assert_array_equal(values[dual], z[dual])
    def verify(item, mask):
        require(int(sum(mask)) == item["n"] and item["groups"] == len(set(info["group"][mask])), "n")
        for name, v in d.items():
            require(item["correct"][name] == int(sum((y == v) & mask)), "hits")
    verify(row["full"], np.ones(len(y), bool))
    for name, mask in dict(pair=dual, single=single, fallback=rest, rare=h > 0, usual=h < 0).items():
        verify(row["parts"][name], mask)
    joint = dual.copy()
    for name in ("shoulder", "wrist", "elbow"):
        verify(row["support"][name], info[name] != 0)
        joint &= info[name] != 0
    verify(row["support"]["joint"], joint)
    fixed = int(sum((y == d["hand"]) & ~dual))
    for key, labels in (("blocked", info["block"]), ("pooled", np.zeros_like(h))):
        verify_null(row[key], labels[dual], h[dual], a[dual], y[dual], fixed)


def diagnose(prev, blind):
    seal(prev/"data/inputs", INPUTS)
    seal(prev/"data/keys", KEYS)
    meta = array(blind/"transfer.npz")
    out = {}
    for key in MODELS:
        x = array(prev/f"data/inputs/{key}_transfer.npz")
        z = array(prev/f"data/keys/{key}_score.npz")
        pred = array(blind/f"transfer_{key}.npz")
        ix = x["use"]
        np.testing.assert_array_equal(ix, np.flatnonzero(meta["state"] == 3))
        for u, v in (("baseline", "hand"), ("direct", "direct")):
            np.testing.assert_array_equal(z[u], pred[v])
        a, ref, y = pred["action"][ix], z["ref"][ix], z["y"][ix]
        h = x["p"]
        np.testing.assert_array_equal(h, meta["hand"][ix])
        np.testing.assert_array_equal(np.sign(x["a"].sum(1)), a)
        same = np.sign(x["a"][:, 0]) == np.sign(x["a"][:, 1])
        correct = a*h == y
        def summary(mask):
            def n(q):
                return int(sum(mask & q))
            return dict(n=int(mask.sum()), correct=n(correct), identity_conflict=n(ref != h),
                        action_conflict=n(a != ref*y), cancelled=n((ref != h) & correct),
                        disagree=n(~same), errors_among_disagree=n(~same & ~correct),
                        errors_among_agree=n(same & ~correct))
        for name, mask in (("rare", h == 1), ("usual", h == -1)):
            cell = out.setdefault(name, {})
            cell[key] = dict(n=int(mask.sum()), missing=int(sum(mask & (ref == 0))),
                             correct=int(sum(mask & correct)), matched=summary(mask & (ref != 0)),
                             strict=summary(mask & z["strict"][ix] & (ref != 0)))
        if key == "q4":
            other, original = correct, z
        else:
            for field in ("ref", "strict", "y", "noun"):
                np.testing.assert_array_equal(z[field], original[field])
            for name, mask in (("rare", h == 1), ("usual", h == -1)):
                out[name]["agreement"] = {str(i)+str(j): int(sum(mask & (other == i) & (correct == j)))
                                          for i in (0, 1) for j in (0, 1)}
    return out


def run(base, archive, first, mid, new, old, prev, blind, scores, out):
    require(digest(PROTOCOL.with_name("diagnostic.md")) == NOTE, "supplement")
    seal(blind, BLIND)
    report = load(scores, RESULTS)
    gold = targets(base, mid, new, old, blind)
    for i, panel in enumerate(PANELS):
        meta = array(blind/f"{panel}.npz")
        if i < 2:
            root = (first, new)[i]
            photos = load(root/"blind/views.json", VIEWS[i])
            joints = load(root/"pose/joints.json", POSE[i])
            require(all(r["sha"] == v["sha"] and r["i"] == j for j, (r, v) in
                        enumerate(zip(joints, photos, strict=True))), "pose binding")
            labels = [p["name"] for p in photos]
            np.testing.assert_array_equal(labels, meta["group"])
            if i == 1:
                jobs = load(root/"pose/jobs.json")
                direct = [job for job in jobs if not job["points"]]
                require(all(r[k] == v[k] for r, v in zip(direct, photos, strict=True)
                            for k in ("sha", "name", "person", "size")), "direct row")
        else:
            pub, idx, _, _ = plan(base)
            ids = array(old/"input/target.npz")["ids"]
            links = {r["id"]: r for r in checked(archive, "public.jsonl", "inputs.seal.json")}
            require(all(pub[j]["sha"] == links[idx[j]["id"]]["sha"] for j in ids), "mirror")
            labels = [pub[j]["question"] for j in ids]
            np.testing.assert_array_equal(meta["group"], components(pub, idx)[ids])
        np.testing.assert_array_equal(np.unique(labels, return_inverse=True)[1], meta["block"])
        for key in MODELS:
            audit(report["panels"][panel][key], meta, array(blind/f"{panel}_{key}.npz"), gold[panel])
    summary = diagnose(prev, blind)
    dump(out, dict(results=RESULTS, supplement=NOTE, transfer=summary, distributions=12,
                   panels=len(PANELS), models=len(MODELS)))
    print("verified 12 distributions", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=10)
    run(*parser.parse_args().paths)
