"""Blind rendering and score conversion shared by MQ34 capture and replay.

Specs carry row ordinals, text, anonymous points and a swap flag only.
Sign convention: positive is the second screen slot, then anatomical right.
"""
from hashlib import sha256

import numpy as np
from mq8_data import checked, digest
from mq8_vlm import CLASSES, tag
from mq16_features import prompt as original
from mq16_fit import load, require
from mq23_transfer import verify, PREDICTIONS
from mq25_data import MODELS
from mq31_chains import prompt as action
from mq33_inputs import rows
from mq33_capture import replay

SCENES = ("frame", "question")


def settings(archive, key):
    verify(archive, PREDICTIONS)
    path = archive/key
    require(digest(path/"config.json") == load(path/"seal.json")["files"]["config.json"], "config")
    cfg = load(path/"config.json")
    require(cfg["model"] == MODELS[key] and tuple(cfg["labels"]) == CLASSES and
            cfg["pixels"] == [65536, 524288] and cfg["batch"] == 4 and not cfg["thinking"],
            "historical protocol")
    return cfg


def specifications(r, part, pairs):
    """Two options and two colors per distinct pair; preserve original whitespace."""
    require(part in ("hand", "leg", "foot") and
            [s[2:].strip() for s in r["options"]] == ["Left", "Right"], "option format")
    requests = [("choice"+str(i), original(r, mode), None, None)
                for i, mode in enumerate(("native", "swap"))]
    labels = {}
    seen = []
    for branch, pts in pairs.items():
        if not pts:
            labels[branch] = None
            continue
        require(len(pts) == 2 and pts[0][0] < pts[1][0] and np.shape(pts) == (2, 2)
                and np.isfinite(pts).all(), "anonymous pair")
        if pts not in seen:
            text = (action(r["question"], part) if part != "hand" else
                    r["question"]+"\nIdentify the hand by the color of the ring on it. Respond with a single color word.")
            requests.extend((f"act{len(seen)}_{j}", text, pts, j) for j in (0, 1))
            seen.append(pts)
        labels[branch] = seen.index(pts)
    return requests, labels


def fingerprint(i, spec):
    from mq33_capture import encode
    name, text, pts, swap = spec
    return dict(i=int(i), view=name, prompt_sha=sha256(text.encode()).hexdigest(),
                geometry_sha=sha256(encode([pts, swap]).encode()).hexdigest())


def render(im, spec):
    _, _, pts, swap = spec
    return tag(im, pts, swap) if pts else im


def margins(requests, labels, scores):
    require(set(scores) == {s[0] for s in requests}, "view coverage")
    arr = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    require(all(v.shape == (10,) and np.isfinite(v).all() for v in arr.values()), "logits")
    raw = [(1-2*i)*(arr[f"choice{i}"][1]-arr[f"choice{i}"][0]) for i in (0, 1)]
    colors = {}
    for key, slot in labels.items():
        if slot is None:
            colors[key] = [0., 0.]
        else:
            variants = [arr[f"act{slot}_{j}"] for j in (0, 1)]
            colors[key] = [(1-2*j)*(np.logaddexp(*v[8:10])-np.logaddexp(*v[6:8]))
                           for j, v in enumerate(variants)]
    return raw, colors


def lower(first, second, capture, public, idx):
    """Replay the private tool archive; export only anonymous positions to requests."""
    replay(first, second, capture)
    mode = load(capture/"metadata.json")["mode"]
    cohort = rows(first, second, mode)
    areas = checked(capture, "anonymous.jsonl", "seal.json")
    require(len(areas) == len(cohort), "positions")
    jobs = []
    for (_, im, job, _), area in zip(cohort, areas):
        i = im["index"]
        r = public[i]
        require(r["name"] == im["name"] and im["sha"] == r["sha"] and
                job == dict(part=idx[i]["part"], question=r["question"]), "photo or prompt mismatch")
        pairs = {k: area[k]["middle"] for k in SCENES}
        requests, labels = specifications(r, job["part"], pairs)
        jobs.append((i, im, requests, labels))
    return mode, jobs
