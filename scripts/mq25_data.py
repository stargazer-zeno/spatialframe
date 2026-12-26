"""Freeze MQ8 auxiliary signals for the MQ16 plan without QA answers.

Usage: python -B scripts/mq25_data.py MQ16 MQ8 NEW. Writes private signed
pairs and input seals. A zero pair means no teacher and is never a target.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump, POSE_SHA, pair
from mq8_read import read_scores, teacher
from mq16_fit import load, require
from mq23_transfer import verify, PREDICTIONS

MODELS = {"q4": "Qwen3.5-4B", "q8": "Qwen3-VL-8B-Instruct"}
MQ16 = {"plan/seal.json": "e3bbe01d2d0307c23f9c60ea9efbab15f64fdc48291a57727341d92a321593da",
        MODELS["q4"]+"/seal.json": "5db50e793818530d837b910c52dcaba469d9a07af8b4866a352787bd281bc9fb",
        MODELS["q8"]+"/seal.json": "cda4f2d7c6920734c2d626f379055d4085e4c5b6c4d1d2d1a99588686ad38bba"}
REPORT = Path("reports/mq25_binding")
SEED = 20261226


def encode(action, left):
    """Positive selects slot 1 for a, positive means slot 1 is person-right for b."""
    require(action.shape == (len(left), 2) and set(left) <= {0, 1}, "invalid pairs")
    return np.column_stack([2*(action.mean(1) > 0).astype(int)-1, 1-2*left])


def sources():
    return {f.name: digest(f) for f in [REPORT/"protocol.md", Path(__file__)] +
            [Path(__file__).with_name("mq"+k+".py") for k in ("8_data", "8_read", "23_transfer")]}


def locked(folder):
    seal = load(folder/"seal.json")
    require(seal["sources"] == sources() and seal["mq8"] == PREDICTIONS and
            seal["mq16"] == MQ16, "invalid signal provenance")
    verify(folder, seal["files"])
    with np.load(folder/"signals.npz", allow_pickle=False) as f:
        data = dict(f)
    for a in data.values():
        require(a.shape == (1072, 2) and np.isin(a, [-1, 0, 1]).all()
                and np.array_equal(a[:, 0] == 0, a[:, 1] == 0), "invalid signals")
    require(np.array_equal(data["q4"][:, 1], data["q8"][:, 1]), "pose mismatch")
    return data


def build(source, archive, out):
    if not __debug__:
        raise RuntimeError("use assertions")
    verify(source, MQ16)
    verify(archive, PREDICTIONS)
    plan = source/"plan"
    rows, idx = [checked(plan, n+".jsonl", "seal.json") for n in ("public", "index")]
    require(len(rows) == len(idx) == 1072, "plan size")
    lookup = {j["id"]: i for i, j in enumerate(idx) if j["part"] == "hand"}
    require(len(lookup) == 324, "hand count")
    labels = checked(archive, "teacher.jsonl", "pose.seal.json")
    points = checked(archive, "regions.jsonl", "pose.seal.json")
    require(load(archive/"pose.seal.json")["weight"] == POSE_SHA, "pose version")
    for t, p in zip(labels, points):
        require(t["id"] == p["id"] and t["evidence_verified"] is False
                and pair(t["joints"], *t["size"]) == (p["points"], t["left_index"]), "bad slots")
    signals, summary = {}, {}
    for branch, model in MODELS.items():
        cfg = load(archive/branch/"config.json")
        require(cfg["model"] == model and cfg["revision"] == load(source/model/"config.json")["revision"],
                "model mismatch")
        public, mask, _, _, colors = read_scores(archive, archive/branch)
        z = teacher(archive, [r["id"] for r in public], mask)
        full, old = [], []
        common = 0
        for k, r in enumerate(public):
            if r["id"] not in lookup:
                continue
            i = lookup[r["id"]]
            require(all(r[t] == rows[i][t] for t in ("sha", "question", "options"))
                    and r["group"] == idx[i]["group"], "shared row mismatch")
            common += 1
            if mask[k]:
                full.append(i)
                old.append(k)
        require(common == 240 and len(set(full)) == len(old) == 184, "coverage")
        views = colors[old, 0]
        tag = encode(views, z[old])
        arr = np.zeros((len(rows), 2), dtype=np.int8)
        arr[full] = tag
        signals[branch] = arr
        info = dict(covered=len(full), common=common, sources=len({idx[i]["group"] for i in full}),
                    questions=len({rows[i]["question"] for i in full}),
                    folds=np.bincount([idx[i]["fold"] for i in full]).tolist(),
                    action_second=int((tag[:, 0] > 0).sum()), rare=int((tag[:, 1] > 0).sum()),
                    color_changes=int(((views[:, 0] > 0) != (views[:, 1] > 0)).sum()),
                    ties=int((views.mean(1) == 0).sum()))
        require(info["folds"] == [67, 38, 34, 45] and info["sources"] == 184
                and info["questions"] == 158, "group counts")
        summary[branch] = info
    require(np.array_equal(signals["q4"][:, 1], signals["q8"][:, 1]), "different tools")
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/"signals.npz", **signals)
    dump(out/"seal.json", dict(files={"signals.npz": digest(out/"signals.npz")},
                                sources=sources(), mq8=PREDICTIONS, mq16=MQ16, summary=summary))
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "archive", "out"):
        cli.add_argument(k, type=Path)
    build(**vars(cli.parse_args()))
