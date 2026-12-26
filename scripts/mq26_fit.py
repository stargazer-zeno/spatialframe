"""Probe MQ8 joint order on fixed MQ16 features, without MirrorQA answers.

Run python -B scripts/mq26_fit.py MQ16 MQ8 MQ25 NEW. The private output
contains aligned tool signs, fold predictions and a checksum manifest.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import pair, digest, dump, checked, POSE_SHA
from mq16_fit import require, load, check_archive, DEPTHS
from mq16_features import MODES
from mq23_transfer import verify, PREDICTIONS
from mq25_data import MODELS, MQ16, locked
from mq25_fit import code as old_code, verify_split, FOLDS
from mq25_heads import affine, apply

MQ25 = {"aux/seal.json": "788c9f8e36405944cf6670b43c50387ff059797ae1d38a625c92ed217fc342bd",
        "fit/seal.json": "7881554a4155748d0fe322ab94ebb5ae535e9f8e8db86026c519a2252827d702"}
REPORT = Path("reports/mq26_order")
VIEWS = ("native", "swap", "word", "text")
TARGETS = ("S", "W", "H", "D")


def provenance():
    return dict(mq16=MQ16, mq8=PREDICTIONS, mq25=MQ25, protocol=digest(REPORT/"protocol.md"),
                fit=digest(Path(__file__)), dependencies=old_code())


def proper(a, b, c, d):
    """Strictly interior, transverse segment intersection."""
    def cross(u, v, w):
        return (v[0]-u[0])*(w[1]-u[1]) - (v[1]-u[1])*(w[0]-u[0])
    return cross(a, b, c)*cross(a, b, d) < 0 and cross(c, d, a)*cross(c, d, b) < 0


def geometry(pts, w, h):
    """Missing or tied axis = 0. Unknown polyline intersection = -1."""
    require(len(pts) == 133 and np.isfinite(pts).all(), "invalid joints")
    centers, left = pair(pts, w, h)
    require(left in (0, 1), "unavailable hands")
    gap = max(8, .035*min(w, h))

    def valid(i):
        x, y, p = pts[i]
        return p >= .5 and 0 <= x < w and 0 <= y < h

    def dx(i):
        return pts[i+1][0]-pts[i][0] if valid(i) and valid(i+1) else 0.

    hand = (1-2*left)*(centers[1][0]-centers[0][0])
    delta = np.array([dx(5), dx(9), hand])
    s, wrist, hand = np.sign(delta).astype(int)
    fallback = sum(sum(valid(i) for i in range(j, j+21)) < 5 for j in (91, 112))
    cross = -1
    if all(map(valid, range(5, 11))):
        cross = int(any(proper(pts[i], pts[i+2], pts[j], pts[j+2])
                        for i in (5, 7) for j in (6, 8)))
    return [s, wrist, hand, -s*hand], np.abs(delta) >= gap, fallback, cross


def inputs(source, archive, prior):
    verify(source, MQ16)
    verify(archive, PREDICTIONS)
    verify(prior, MQ25)
    tags = locked(prior/"aux")
    plan = source/"plan"
    rows, idx = [checked(plan, n+".jsonl", "seal.json") for n in ("public", "index")]
    folds = np.array([r["fold"] for r in idx])
    verify_split(rows, idx, folds)
    public = checked(archive, "public.jsonl", "inputs.seal.json")
    tool, points = [checked(archive, n+".jsonl", "pose.seal.json") for n in ("teacher", "regions")]
    require(len(public) == len(tool) == len(points) == 264 and
            load(archive/"pose.seal.json")["weight"] == POSE_SHA, "pose inputs")
    data = {}
    for row, t, p in zip(public, tool, points):
        require(row["id"] == t["id"] == p["id"] and t["evidence_verified"] is False
                and pair(t["joints"], *t["size"]) == (p["points"], t["left_index"]), "slots")
        data[t["id"]] = row, t
    hand = np.flatnonzero([r["part"] == "hand" for r in idx])
    require(len(hand) == 324 and len(data) == len(public), "hand counts")
    obs = {}
    for i in hand:
        if idx[i]["id"] not in data:
            continue
        r, t = data[idx[i]["id"]]
        require(all(r[n] == rows[i][n] for n in ("sha", "question", "options")) and
                r["group"] == idx[i]["group"], "alignment")
        if t["left_index"] is not None:
            obs[i] = geometry(t["joints"], *t["size"])
    use = np.array(sorted(obs))
    require(len(use) == 184 and len({idx[i]["group"] for i in use}) == 184, "cohort")
    y, ok, fallback, cross = map(np.array, zip(*(obs[i] for i in use)))
    for tag in tags.values():
        require(np.array_equal(use, np.flatnonzero(tag[:, 1])) and
                np.array_equal(y[:, 2], tag[use, 1]), "MQ25 identity mismatch")
    first = {}
    canonical = [first.setdefault((r["question"], tuple(r["options"])), i)
                 for i, r in enumerate(rows)]
    return dict(index=use, y=y, ok=ok, fallback=fallback, cross=cross, fold=folds[use],
                prompt=np.array(canonical)[use], common=ok.all(1))


def oof(x, y, folds):
    """One joint fit for two orders or one fit for a duplicated single input."""
    require(x.ndim == 3 and len(x) == len(y) == len(folds) and x.shape[1] in (1, 2)
            and set(folds) == set(FOLDS) and np.isin(y, (-1, 1)).all(), "probe inputs")
    out = np.empty((len(y), x.shape[1], y.shape[1]))
    prior = np.empty_like(y, dtype=float)
    for k in FOLDS:
        test = folds == k
        train = x[~test].astype(float)
        if train.shape[1] == 1:
            train = np.repeat(train, 2, axis=1)
        head = affine(train, y[~test])
        out[test] = apply(x[test].astype(float), head)
        prior[test] = y[~test].mean(0)
    require(np.isfinite(out).all(), "nonfinite scores")
    return out, prior


def probe(states, data):
    use, common = data["index"], data["common"]
    fold, y = data["fold"], data["y"]
    x = np.stack([states[MODES.index(k), use, -1] for k in VIEWS[:2]], 1)
    anchor, _ = oof(x, y[:, 2:3], fold)
    require((anchor < -1e-12).all(), "MQ25 anchor collapse not reproduced")
    layers = []
    for layer in range(len(DEPTHS)):
        x = np.stack([states[MODES.index(k), data["prompt"] if k == "text" else use, layer]
                      for k in VIEWS], 1)[common]
        parts = []
        for a, b in ((0, 2), (2, 3), (3, 4)):
            scores, prior = oof(x[:, a:b], y[common], fold[common])
            parts.append(scores)
        layers.append(np.concatenate(parts, 1))
    return np.stack(layers), prior, anchor[..., 0]


def run(source, archive, previous, out):
    data = inputs(source, archive, previous)
    public = load(source/"plan/seal.json")["files"]["public.jsonl"]
    out.mkdir(parents=True, exist_ok=False)
    models = {}
    for key, model in MODELS.items():
        states, _, cfg, _, _ = check_archive(source/model, model, public)
        scores, prior, anchor = probe(states, data)
        models[key] = dict(name=model, revision=cfg["revision"], depths=cfg["depths"])
        np.savez(out/(key+".npz"), scores=scores, prior=prior, anchor=anchor)
    np.savez(out/"order.npz", **data)
    dump(out/"seal.json", dict(sources=provenance(), models=models, targets=TARGETS, views=VIEWS,
                                files={p.name: digest(p) for p in out.glob("*.npz")}))
    print("Sealed", out, "all", len(data["index"]), "common", int(data["common"].sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "previous", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
