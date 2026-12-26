"""Independent raw-side, nearest-hand, pose, projection and bootstrap audit.

python -B scripts/mq57_verify.py HAKE HALPE PANEL POSE Q4_RUN Q8_RUN SCORE NEW.json
Rebuild the two primary contrasts without the scoring functions.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile
import numpy as np
from mq8_data import read, digest, dump
from mq16_fit import load, require
from mq23_join import PINS, MEMBER
from mq23_transfer import verify


def sign(x):
    if not np.isfinite(x):
        raise ValueError("score")
    return int(x > 0) if abs(x) > 1e-12 else -1


def annotations(hake, halpe, panel):
    for name, expected in PINS.items():
        require(digest((halpe if "halpe" in name else hake)/name) == expected, "source hashes")
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as z:
        h = json.load(z.extractfile(MEMBER))
    hoi = {int(i): (n, v) for i, n, v in
           (t.split() for t in (hake/"hico_hoi_list.txt").read_text().splitlines() if t.strip())}
    data = load(halpe/"halpe_train_v1.json")
    pics = {r["id"]: r["file_name"] for r in data["images"]}
    raw = {}
    ambiguous = 0
    rows = load(panel/"rows.json")
    require(len({r["path"] for r in rows}) == 112 == len(rows), "unique photos")
    for r in data["annotations"]:
        k = np.array(r["keypoints"]).reshape(-1, 3)
        raw.setdefault(pics[r["image_id"]], []).append((r["bbox"], k))
    result = []
    for r in rows:
        key = Path(r["path"]).name
        sides = {int(st["human_part"] == 6) for a in h[key]["labels"]
                 if a["human_bbox"] == r["person"] and a["object_bbox"] == r["obj"]
                 and hoi[a["hoi_id"]] == (r["name"], "hold") for st in a["action_labels"]
                 if st["partstate"] == 0 and st["human_part"] in (6, 9)}
        require(len(sides) == 1, "single held side")
        hand = sides.pop()
        # An image can have duplicate wrists for different Halpe person boxes.
        # Reproduce the original MQ23 match before comparing wrist positions.
        x, y, u, v = r["person"]
        ranks = []
        for i, ((a, b, w, height), _) in enumerate(raw[key]):
            if a < 0 or b < 0 or a+w > r["size"][0] or b+height > r["size"][1] or min(w, height) <= 0:
                continue
            intersection = max(0, min(a+w, u)-max(a, x))*max(0, min(b+height, v)-max(b, y))
            ranks.append((intersection/((u-x)*(v-y)+w*height-intersection), i))
        ranks.sort(reverse=True)
        require(ranks and ranks[0][0] >= .5 and (len(ranks) == 1 or
                ranks[0][0]-ranks[1][0] >= .1-1e-12), "unique source person")
        k = raw[key][ranks[0][1]][1]
        require(sorted(k[9:11, :2].tolist()) == r["points"], "anonymous points")
        ambiguous += int(sum(sorted(z[9:11, :2].tolist()) == r["points"] for _, z in raw[key]) > 1)
        require(all(k[9:11, 2] == 2), "wrist visibility")
        order = int(k[9, 0] > k[10, 0])
        fingers = []
        for start in (95, 116):
            block = k[start:start+20]
            fingers.append(block[(block[:, 2] == 2) & (block[:, :2] >= 0).all(1)
                                 & (block[:, :2] < r["size"]).all(1), :2])
        points = ([v.mean(0) for v in fingers] if min(map(len, fingers)) >= 5 else k[9:11, :2])
        center = np.mean(np.reshape(r["obj"], (2, 2)), 0)
        d = np.linalg.norm(np.array(points)-center, axis=1)
        near = -1 if abs(d[0]-d[1]) <= 1e-10 else int(d[0] > d[1]) ^ order
        result.append([hand, order, near])
    require(set(Counter((r["name"], a, b) for r, (a, b, _) in zip(rows, result)).values()) == {1},
            "factorial support")
    return rows, np.asarray(result).T, ambiguous


def check_one(key, folder, truth, rows, joints, score, expected):
    a, h, near = truth
    t = a ^ h
    v = load(score/(key+".json"))
    pred = np.array([x["scores"] for x in read(folder/"scores.jsonl")])
    states = np.load(folder/"states.npy", allow_pickle=False)
    projection = np.load(folder/"projection.npy", allow_pickle=False)
    err = np.abs(states.astype(float) @ projection.astype(float).T-pred).max()
    require(err < 1e-3, "state projection")
    z = pred.reshape(len(a), 4, 2, 10)
    # Independent stable color probabilities, log ratios and option-order correction.
    probs = np.exp(z-z.max(axis=-1, keepdims=True))
    odds = np.log(probs[..., 8:10].sum(-1)/probs[..., 6:8].sum(-1))
    odds[:, 0] = np.log(probs[:, 0, :, 1]/probs[:, 0, :, 0])
    decisions = np.vectorize(sign)((odds[:, :, 0]-odds[:, :, 1])*.5)
    poses = []
    for i, (r, j, d) in enumerate(zip(rows, joints, v, strict=True)):
        p = np.asarray(j["joints"][9:11])
        q = np.asarray(r["points"])
        costs = np.linalg.norm(p[:, None, :2]-q[None, :, :], axis=2)
        ok = (p[:, 2] >= .5).all() and (p[:, :2] >= 0).all() and (p[:, :2] < r["size"]).all()
        poses.append(sign(np.trace(costs)-np.trace(costs[:, ::-1])) if ok else -1)
        require(d["i"] == i and [d[k] for k in ("side", "left", "target", "pose", "nearest")]
                == [a[i], h[i], t[i], poses[-1], near[i]], "annotation mapping")
        require([d[k] for k in ("direct", "identity", "action", "boxed")] == decisions[i].tolist(),
                "decision mapping")
    pose = np.asarray(poses)
    use = pose != -1
    direct, who, act, box = decisions.T
    for name, x, y in (("action_pose", act, pose), ("boxed_pose", box, pose),
                       ("nearest_pose", near, pose), ("action_identity", act, who)):
        correct = np.where((x < 0) | (y < 0), direct, (x != y).astype(int)) == a
        require(int(correct.sum()) == expected["combinations"][name]["correct"], "fallback")
    # Noun blocks are sorted. Each group contains the four different cells.
    require([r["name"] for r in rows] == sorted(r["name"] for r in rows), "group order")
    indices = np.random.default_rng(20261226).choice(28, (10000, 28))
    for k, x, y, mask in (("primary", act != t, pose != h, use),
                          ("box_gain", box == t, act == t, np.ones(len(t), bool))):
        values = ((x.astype(int)-y)*mask).reshape(28, 4).sum(1)
        n = mask.reshape(28, 4).sum(1)[indices].sum(1)
        stats = values[indices].sum(1)[n > 0]*100/n[n > 0]
        np.testing.assert_allclose(np.quantile(stats, [.025, .975]), expected["gaps"][k]["ci"],
                                   rtol=0, atol=1e-10)
    return dict(rows=len(v), predictions=int(decisions.size), intervals=2, max_error=float(err))


def run(hake, halpe, panel, pose, q4, q8, score, output):
    verify(score, load(score/"seal.json")["files"])
    rows, truth, duplicate = annotations(hake, halpe, panel)
    models = load(score/"results.json")["models"]
    result = {k: check_one(k, f, truth, rows, load(pose/"joints.json"), score, models[k])
              for k, f in (("q4", q4), ("q8", q8))}
    result['duplicate_wrist_pairs'] = duplicate
    print(result)
    dump(output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("hake", "halpe", "panel", "pose", "q4", "q8", "score", "output"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
