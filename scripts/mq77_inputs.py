"""Rebuild the MQ77 paired training observations, separating routes and outcomes.

python -B scripts/mq77_inputs.py MQ57 MQ58 MQ60 MQ61 OLD4 OLD8 MID4 MID8 NEW4 NEW8 NEW_DIR
The six capture folders are the sealed model runs in block order. No image access.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_policy import first, order, require, schedules, sign

MODELS = ("q4", "q8")
SEALS = ("e7196910cd5e6ed53a25d8f9a8cda5fe80ad8a4fe60f004ef10d65e1c5152a28",
         "c4569b08c13c7254dc2e9d9defbed1d36a62c82a40982c93147dca31901626a6",
         "392f362becad2c4ee1e0416b1acb2281d91c109ecbb5a2a5836277af78848a1c")
TRAIN = "6032f3ae845ac46945aeee1558f70d0904c418a98e1d2a6905b38e47689be8b2"
VIEWS = ("e964b92681f0030874b3aea1a8c1e20ba5d360cc51fbcbcdcdf563eb5d9320bd",
         "7155aaab5773655f8f8686cdd4d7f48ba3ee76e721585dcd5291ea3d0e814bd8")
MAP = ("c22fa1004558343af4e75ff78729e86dd7672693a7d5c5037e2f01092372fe96",
       "89af611e72aceead1abf0ad2ec4c12122d2c7d95b2440ed19dbcca7d1b3a652a")
PROTOCOL = Path(__file__).resolve().parents[1] / "reports/mq77_repair/protocol.md"


def load(path, pin=None):
    if pin is not None:
        require(digest(path) == pin, "version " + path.name)
    return json.loads(path.read_bytes())


def seal(root, pin):
    meta = load(root / "seal.json", pin)
    for name, sha in meta["files"].items():
        require(digest(root / name) == sha, "component mismatch")
    return meta


def binary(values):
    v = np.asarray(values)
    require(np.isin(v, (-1, 0, 1)).all(), "invalid historical prediction")
    return np.where(v == -1, 0, 2*v - 1)


def capture(path, pin, key, original, n):
    meta = load(path / "seal.json", pin)
    config = load(path / "config.json", meta["files"]["config.json"])
    require(config["key"] == key and config["source"] == digest(original), "prompt order")
    require(digest(path / "scores.jsonl") == meta["files"]["scores.jsonl"], "predictions")
    rows = read(path / "scores.jsonl")
    require(len(rows) == n and all(i == r["i"] for i, r in enumerate(rows)), "row order")
    scores = np.array([r["scores"] for r in rows], dtype=float)
    tokens = np.array([r["tokens"] for r in rows])
    require(tokens.shape == scores.shape[:2] and (tokens > 0).all(), "token accounting")
    return scores, tokens, config["revision"]


def original(images, saved, scores, tokens):
    require(scores.shape == (112, 8, 10), "supplied panel")
    names = ("direct", "identity", "action", "boxed")
    def col(key):
        return np.array([r[key] for r in saved])
    for i, (r, v) in enumerate(zip(saved, images, strict=True)):
        require(r["i"] == i and r["noun"] == v["name"] and
                (r["left"] ^ r["target"]) == r["side"], "supplied linkage")
    raw = {}
    for j, name in enumerate(names):
        m = order(scores[:, 2*j:2*j+2], choice=j == 0)
        raw[name] = sign(m.mean(axis=1))
        require(np.array_equal(raw[name], binary(col(name))), "paired sign " + name)
    sha = np.array([r["sha"] for r in images])
    start = schedules(sha)["hash"][0]
    raw["one"] = sign(first(order(scores[:, 4:6]), start))
    boxes = np.array([v["obj"] for v in images])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    points = np.array([v["points"] for v in images])
    distances = np.linalg.norm(centers[:, None] - points, axis=2)
    raw["wrist"] = sign(distances[:, 0] - distances[:, 1])
    return dict(**raw, sha=sha, noun=col("noun"), pose=binary(col("pose")),
                left=binary(col("left")), y=binary(col("side")), start=start, tokens=tokens)


def align(d, jobs, mapping, images, history, second):
    idx = np.flatnonzero(d["block"] == int(second))
    require(len(idx) == (114 if second else 84), "conditional denominator")
    direct_id, previous = [], []
    for i in idx:
        row, j = d["row"][i], d["job"][i]
        im, rec, job, link = images[row], history[row], jobs[j], mapping[row]
        which = link["action"] if second else link["refs"]["R"]
        require(which is not None and which[0] == j and 1-2*which[1] == d["h"][i]
                and job["i"] == row and job["sha"] == im["sha"] == d["sha"][i]
                and job["points"][0][0] < job["points"][1][0] and
                job["name"] == im["name"] == d["noun"][i], "automatic linkage")
        if second:
            k = link["direct"]
            require(jobs[k]["i"] == row and jobs[k]["sha"] == job["sha"]
                    and not jobs[k]["points"] and link["count"] == 2, "direct prompt")
            da, aa, gold = rec["pred"]["D"], rec["pred"]["R"], rec["y"]
        else:
            k = row
            da, aa, gold = rec["D"]["answer"], rec["R"]["answer"], rec["truth"]
        require(2 * gold - 1 == d["y"][i], "historical label")
        previous.append((aa, da))
        direct_id.append(k)
    return idx, direct_id, binary(previous)


def run(old, mid, new, prior, captures, out):
    sources = [seal(r / "score", pin) for r, pin in zip((old, mid, new), SEALS)]
    images = [load(r / "blind/views.json", pin) for r, pin in zip((old, new), VIEWS)]
    require(list(map(len, images)) == [112, 242] and
            len({r["sha"] for group in images for r in group}) == 354, "photo overlap")
    geo = [mid / "geometry", new / "pose"]
    maps = [load(p / "map.json", pin) for p, pin in zip(geo, MAP)]
    jobs = [load(p / "jobs.json") for p in geo]
    require(digest(prior / "input/train.npz") == TRAIN, "prior table")
    with np.load(prior / "input/train.npz", allow_pickle=False) as data:
        d = dict(data)
    require(len(set(d["sha"])) == len(d["sha"]) == 198 and
            set(d["noun"][d["block"] == 0]).isdisjoint(d["noun"][d["block"] == 1]),
            "source overlap")
    require(np.isin(d["h"], [-1, 1]).all() and np.isin(d["ref"], [-1, 1]).all(), "mapping")
    out.mkdir()
    versions = {}
    for m, key in enumerate(MODELS):
        streams = []
        for i, (src, original_file, n) in enumerate(zip(sources,
                [old / "blind/seal.json", geo[0] / "jobs.json", geo[1] / "jobs.json"],
                [112, len(jobs[0]), len(jobs[1])])):
            pin = src["captures" if i == 2 else "source"][key]
            raw, cost, revision = capture(captures[2*i+m], pin, key, original_file, n)
            require(versions.setdefault(key, revision) == revision, "model version")
            streams.append((raw, cost))
        z, t = streams[0]
        annotation = original(images[0], load(old / "score" / (key + ".json")), z, t)
        np.savez(out / (key + "_supplied.npz"), **annotation)
        for block in (0, 1):
            history = (load(new / "score/records.json")[key] if block
                       else load(mid / "score" / (key + ".json")))
            idx, ids, previous = align(d, jobs[block], maps[block], images[block], history, block)
            act, act_tokens = streams[block + 1]
            src, src_tokens = streams[2 if block else 0]
            key_rows = d["job"][idx]
            require(np.array_equal(act[key_rows], d[key][idx]), "paired color replay")
            a = order(act[key_rows]) * d["h"][idx, None]
            direct = order(src[ids, :2], choice=True)
            answers = sign(np.stack((a.mean(axis=1), direct.mean(axis=1)), axis=1))
            require(np.array_equal(answers, previous), "old answers")
            visible, costs = {}, {}
            for k, (j, l) in schedules(d["sha"][idx]).items():
                visible[k] = np.stack([first(a, j), first(direct, l)], axis=1)
                ac, dc = act_tokens[key_rows], src_tokens[ids, :2]
                costs[k] = np.stack([ac.sum(axis=1) + first(dc, l),
                                     dc.sum(axis=1) + first(ac, j)], axis=1)
            stem = key + "_" + str(block)
            np.savez(out / (stem + "_first.npz"), **visible)
            np.savez(out / (stem + "_out.npz"), answers=answers, y=d["y"][idx],
                     noun=d["noun"][idx], a=a, direct=direct, sha=d["sha"][idx],
                     pose=d["h"][idx], ref=d["ref"][idx], located=d["located"][idx],
                     usual=np.stack([ac.sum(axis=1), dc.sum(axis=1)], axis=1), **costs)
            print(key, block, len(idx), len(set(d["noun"][idx])), "conditional rows, nouns")
    dump(out / "seal.json", dict(versions=versions, source=TRAIN, protocol=digest(PROTOCOL),
         code=digest(Path(__file__)), files={p.name: digest(p) for p in out.glob("*.npz")}))
    print("Verified prompt streams", versions, digest(out / "seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "mid", "new", "prior"):
        parser.add_argument(name, type=Path)
    parser.add_argument("captures", type=Path, nargs=6)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
