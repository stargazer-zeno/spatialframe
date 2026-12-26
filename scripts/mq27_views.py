"""Freeze native and marked-hand MirrorQA decisions before scoring MQ27.

Usage: python -B scripts/mq27_views.py MQ8 MQ16 NEW. Reads only sealed
training inputs, tool output and logits. Saved arrays are private.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump, pair, POSE_SHA
from mq8_read import read_scores, teacher
from mq16_fit import require, load, REVISIONS
from mq23_transfer import verify, PREDICTIONS
from mq25_data import MODELS, MQ16
from mq25_score import sign

REPORT = Path("reports/mq27_source")


def provenance():
    return dict(mq8=PREDICTIONS, mq16=MQ16["plan/seal.json"],
                protocol=digest(REPORT/"mirror.md"), script=digest(Path(__file__)),
                dependencies={p: digest(Path(__file__).with_name(p+".py"))
                              for p in ("mq8_read", "mq8_data", "mq25_score", "mq16_data")})


def plan(source, archive):
    verify(archive, PREDICTIONS)
    verify(source, {"plan/seal.json": MQ16["plan/seal.json"]})
    rows, idx = [checked(source/"plan", k+".jsonl", "seal.json") for k in ("public", "index")]
    look = {r["id"]: (r, q) for r, q in zip(idx, rows) if r["part"] == "hand"}
    jobs = checked(archive, "public.jsonl", "inputs.seal.json")
    require(len(look) == 324 and len(jobs) == 264 and
            all(len({r[k] for r in jobs}) == 264 for k in ("sha", "id", "group")), "source counts")
    mask = np.array([j["id"] in look for j in jobs])
    for j in jobs:
        require([k[2:].strip() for k in j["options"]] == ["Left", "Right"], "option order")
        if j["id"] in look:
            r, q = look[j["id"]]
            require(j["group"] == r["group"] and
                    all(j[k] == q[k] for k in ("question", "sha", "options")), "training overlap")
    require(mask.sum() == 240, "cohort drift")
    return jobs, mask


def margins(jobs, entries):
    """Return both right-minus-left scores, independent of file order."""
    raw = {}
    for r in entries:
        if r["view"] in ("choice0", "choice1"):
            key = r["id"], r["view"]
            require(key not in raw and key[0] == r["image_id"], "choice mapping")
            a, b = r["scores"][:2]
            raw[key] = b-a if key[1] == "choice0" else a-b
    require(len(raw) == 2*len(jobs), "incomplete views")
    return np.array([[raw[r["id"], k] for k in ("choice0", "choice1")] for r in jobs])


def predict(original, colors, hand):
    require(original.shape == colors.shape == (len(hand), 2) and
            np.isfinite(original).all() and np.isfinite(colors).all() and
            np.isin(hand, [-1, 0, 1]).all(), "view alignment")
    motion = sign(colors.mean(1))
    a = sign(original.mean(1))
    b = np.where(hand != 0, motion*hand, a)
    return dict(A=a, B=b, R=np.where(hand > 0, b, a), O=np.where(hand < 0, b, a),
                F=np.where(hand != 0, -motion, a), first=sign(original[:, 0]),
                confidence=abs(original.mean(1)), hand=hand)


def low_mask(confidence, hand):
    use = np.flatnonzero(hand)
    out = np.zeros(len(hand), dtype=bool)
    out[use[np.argsort(confidence[use], kind="stable")[:int((hand > 0).sum())]]] = True
    return out


def run(archive, source, dest):
    require(__debug__, "use normal Python for original checks")
    jobs, mask = plan(source, archive)
    tools, points = [checked(archive, k+".jsonl", "pose.seal.json") for k in ("teacher", "regions")]
    require(len(tools) == len(points) == len(jobs) and
            load(archive/"pose.seal.json")["weight"] == POSE_SHA, "pose")
    for job, row, region in zip(jobs, tools, points):
        require(job["id"] == row["id"] == region["id"] and row["evidence_verified"] is False and
                pair(row["joints"], *row["size"]) == (region["points"], row["left_index"]), "points")
    dest.mkdir(parents=True, exist_ok=False)
    cfg = {}
    for key, model in MODELS.items():
        branch = archive/key
        rows, use, _, _, colors = read_scores(archive, branch)
        info = load(branch/"config.json")
        require(rows == jobs and info["model"] == model and info["revision"] == REVISIONS[model]
                and info["pixels"] == [65536, 524288], "model inputs")
        cfg[key] = {n: info[n] for n in ("model", "revision", "pixels", "dtype", "seed")}
        left = teacher(archive, [r["id"] for r in jobs], use)
        h = np.where(use, 1-2*left, 0)
        require(use.sum() == 200 and (use & mask).sum() == 184 and
                (mask & (h > 0)).sum() == 26, "candidate counts")
        choices = margins(jobs, checked(branch, "logits.jsonl", "seal.json"))
        pred = predict(choices, colors[:, 0], h)
        for name, select in (("common", mask), ("extra", ~mask), ("full", np.ones(len(mask), bool))):
            pred["low_"+name] = low_mask(pred["confidence"][select], h[select])
        np.savez(dest/(key+".npz"), **pred)
    dump(dest/"seal.json", dict(sources=provenance(), models=cfg,
                                files={f.name: digest(f) for f in dest.glob("*.npz")}))
    print("sealed", len(jobs), "training questions at", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "source", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
