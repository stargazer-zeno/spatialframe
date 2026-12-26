"""Independent MQ58 position, score, fallback and paired confidence checks.

python -B scripts/mq58_verify.py MQ57 GEOMETRY Q4_RUN Q8_RUN SCORE NEW.json
Rebuilds proposals from raw wrist detections and checks each per-image answer.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify


def reconstruct(a, b, size):
    p = np.array(a[9:11])
    q = np.array([b[10], b[9]])
    q[:, 0] = size[0]-1-q[:, 0]
    mean = (p+q)*.5
    def bounds(v):
        return ((v[:, :2] >= 0) & (v[:, :2] < size)).all(axis=1)
    def valid(v):
        return bounds(v) & (v[:, 2] >= .5)
    def usable(v):
        return v if v[0, 0] != v[1, 0] else None
    r = usable(p) if valid(p).all() else None
    f = usable(mean) if valid(mean).all() else None
    u = c = r
    if valid(p).sum() == 1 and bounds(p).all() and bounds(q).all():
        anchor = valid(p).argmax()
        fill = mean.copy()
        fill[anchor] = p[anchor]
        u = usable(fill)
        gap = np.linalg.norm(p[:, None, :2]-q[None, :, :2], axis=2)
        span = min(np.linalg.norm(v[0, :2]-v[1, :2]) for v in (p, q))
        if (valid(q)[anchor] and gap.diagonal().max() < span*.5
                and gap.diagonal().max() < gap[:, ::-1].diagonal().min()):
            c = u
    return dict(R=r, F=f, C=c, U=u)


def choices(folder):
    z = np.array([r["scores"] for r in read(folder/"scores.jsonl")])
    x = np.load(folder/"states.npy", allow_pickle=False).astype(float)
    w = np.load(folder/"projection.npy", allow_pickle=False).astype(float)
    diff = float(np.max(np.abs(x @ w.T-z)))
    require(diff < 1e-3 and z.shape == (196, 2, 10), "projection")
    z -= z.max(axis=2, keepdims=True)
    probs = np.exp(z)
    ratio = np.log(probs[:, :, 8:].sum(2)/probs[:, :, 6:8].sum(2))
    d = (ratio[:, 0]-ratio[:, 1])/2
    return np.where(np.abs(d) <= 1e-12, -1, (d > 0).astype(int)), diff


def check_one(k, folder, old, geo, score):
    votes, diff = choices(folder)
    orig = load(old/"pose/joints.json")
    mirrored = load(geo/"flipped.json")
    jobs = load(geo/"jobs.json")
    prior = load(old/"score"/(k+".json"))
    data = load(score/(k+".json"))
    truth = load(old/"blind/views.json")
    mapping = load(geo/"map.json")
    used = set()
    count = 0
    for i, (a, b, r, t, d, m) in enumerate(zip(orig, mirrored, prior, truth, data, mapping, strict=True)):
        require(r["side"] == d["truth"] and r["noun"] == d["noun"], "target")
        for name, coords in reconstruct(a["joints"], b, t["size"]).items():
            item = d[name]
            ref = m["refs"][name]
            require((coords is not None) == item["available"] == (ref is not None), "branch")
            if coords is None:
                require(item["answer"] == r["direct"], "fallback")
                continue
            j, left = ref
            used.add(j)
            order = coords[:, 0].argsort()
            require(left == order[0] and jobs[j]["i"] == i and jobs[j]["sha"] == t["sha"], "ordering")
            np.testing.assert_array_equal(coords[order, :2], jobs[j]["points"])
            v = votes[j]
            require(item["answer"] == (int(order[v]) if v >= 0 else -1), "answer")
            # Compare left/right predictions directly to left/right ground truth.
            gold = np.array(t["points"])[[r["left"], 1-r["left"]]]
            distances = np.linalg.norm(coords[:, None, :2]-gold[None, :, :], axis=2)
            margin = np.trace(distances[:, ::-1])-np.trace(distances)
            unique = abs(margin) > 1e-12
            aligned = distances if margin > 0 else distances[:, ::-1]
            ok = unique and aligned.diagonal().max()*2 < np.linalg.norm(gold[0]-gold[1])
            require(item["identity_ok"] == (margin > 1e-12) and item["located"] == ok and
                    item["unique"] == unique, "geometric quality")
            if unique and v >= 0:
                require(item["action_ok"] == ((item["answer"] == r["side"]) == (margin > 0)), "parity")
            count += 1
    require(used == set(range(len(votes))), "unused requests")
    result = load(score/"results.json")["models"][k]
    hits = {a: np.array([int(r[a]["answer"] == r["truth"]) for r in data]) for a in result["overall"]}
    for a, v in hits.items():
        require(sum(v) == result["overall"][a]["correct"], "total")
    idx = np.random.default_rng(20261226).choice(28, (10000, 28))
    for key, rec in result["gaps"].items():
        a, b = key.split("-")
        v = (hits[a]-hits[b]).reshape(28, 4).mean(1)
        np.testing.assert_allclose(np.percentile(v[idx].mean(1)*100, [2.5, 97.5]),
                                   rec["ci"], atol=1e-10, rtol=0)
    return dict(eligible=count, all_decisions=len(data)*4, requests=len(used),
                max_projection_error=diff, intervals=len(result["gaps"]))


def run(old, geo, q4, q8, score, out):
    seal = load(score/"seal.json")
    verify(score, seal["files"])
    folders = dict(q4=q4, q8=q8)
    require(seal["source"] == {k: digest(v/"seal.json") for k, v in folders.items()}, "archives")
    results = {k: check_one(k, f, old, geo, score) for k, f in folders.items()}
    print(results)
    dump(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "geo", "q4", "q8", "score", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
