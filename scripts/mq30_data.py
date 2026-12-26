"""Input-only MQ30 inventory and whitelisted training-label reader.

Usage: python -B scripts/mq30_data.py MQ16 MQ28 MQ8 INPUTS96 NEW.json.
Checks the original training images, folds and marker coverage. No QA
answers are decoded by the inventory. Fit and score request disjoint IDs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np

from mq8_data import DATA, IMAGES, checked, digest, dump, read
from mq16_data import PART, SIDE, split
from mq16_fit import load, require, FAMILIES
from mq23_transfer import verify, PREDICTIONS
from mq25_data import MODELS, MQ16, SEED
from mq25_fit import verify_split
from mq29_fit import MQ28

REPORT = Path("reports/mq30_limbs")
PARTS = ("hand", "foot", "leg")
LOWER = PARTS[1:]
PATTERNS = {
    "toes_heel": r"toes?|heels?",
    "ankle": r"ankles?",
    "knee": r"knees?|kneel(?:s|t|ing)?",
    "shape": r"bent|bend(?:ing)?|cross(?:ed|ing)?|straight(?:ened)?|upright|perpendicular",
    "lift": r"lift(?:ing|ed)?|rais(?:e|ed|ing)|suspended|off the ground|in the air",
    "surface": r"ground|contact|touch(?:ing|es)?|on (?:the )?(?:ice|chair|bench|skateboard|ball)",
    "depth_motion": r"front|behind|forward[s]?|back(?:wards?)?|ahead",
    "person_position": r"leftmost|rightmost|frontmost|middle|center|other",
    "attire": r"jersey|shirt|jacket|coat|wearing|uniform|in (?:red|blue|white|yellow|orange)",
}


def plan(source):
    verify(source, MQ16)
    p = source/"plan"
    meta = load(p/"seal.json")
    require(meta["manifest"] == digest(DATA/"manifest.json") and meta["seed"] == SEED
            and meta["code"] == digest(Path(__file__).with_name("mq16_data.py")), "input manifest")
    assets = load(DATA/"manifest.json")["outputs"]
    verify(DATA, {k: assets[k] for k in ("train_inputs.jsonl", "sources.jsonl")})
    rows, idx = [checked(p, k+".jsonl", "seal.json") for k in ("public", "index")]
    raw, src = ({r["id"]: r for r in read(DATA/k)} for k in ("train_inputs.jsonl", "sources.jsonl"))
    require(len(rows) == len(idx) == len({r["id"] for r in idx}) == 1072, "row count")
    for r, j in zip(rows, idx):
        q, item = raw[j["id"]], src[j["id"]]
        require(set(r) == {"name", "sha", "question", "options"} and Path(r["name"]).name == r["name"]
                and r["question"] == q["question"] and r["options"] == q["options"]
                and [v[2:].strip() for v in r["options"]] == ["Left", "Right"]
                and r["sha"] == item["image_sha256"] and j["group"] == item["source_group"]
                and PART.match(r["question"])[1].lower() == j["part"] and not SIDE.search(r["question"]),
                "row mismatch")
    folds = np.array([j["fold"] for j in idx])
    part = np.array([j["part"] for j in idx])
    require(Counter(part) == FAMILIES and folds.tolist() == split(
        [(raw[j["id"]], src[j["id"]]) for j in idx]), "fold or family mismatch")
    verify_split(rows, idx, folds)
    return rows, idx, folds, part


def decode(lines, allowed):
    """Read only a leading key until it has been matched to an allowed row."""
    found = {}
    for line in lines:
        match = re.match(rb'^\s*\{\s*"id"\s*:\s*"([0-9a-f]+)"', line)
        require(match is not None, "unexpected record format")
        key = match[1].decode("ascii")
        if key not in allowed:
            continue
        item = json.loads(line)
        require(item["id"] == key and key not in found and item["n"] == 2
                and item["family"] == "human2" and item["answer"] in ("A", "B"), "bad answer row")
        found[key] = 1 if item["answer"] == "B" else -1
    require(set(found) == set(allowed), "missing allowed row")
    return found


def labels(idx, parts):
    require(tuple(parts) in (("hand",), LOWER), "mixed training and target labels")
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "answer hash")
    keep = {j["id"] for j in idx if j["part"] in parts}
    with path.open("rb") as stream:
        gold = decode(stream, keep)
    return np.array([gold.get(j["id"], 0) for j in idx])


def tags(prompt):
    return {key for key, pattern in PATTERNS.items()
            if re.search(r"\b(?:"+pattern+r")\b", prompt, re.I)}


def prior(previous, key, idx):
    verify(previous, MQ28)
    folder = previous/"fit"
    seal = load(folder/"seal.json")
    require(seal["models"] == MODELS, "MQ28 models")
    verify(folder, {key+".npz": seal["files"][key+".npz"]})
    with np.load(folder/(key+".npz"), allow_pickle=False) as z:
        hand = np.flatnonzero([j["part"] == "hand" for j in idx])
        require(np.array_equal(z["index"], hand), "MQ28 hand order")
        select = z["common"]
        a, b, h = z["A"][select], z["B"][select], z["h"][select]
        require(select.sum() == 240 and (h != 0).sum() == 184 and (h > 0).sum() == 26
                and np.isin(h, [-1, 0, 1]).all() and not b[h == 0].any(), "MQ28 coverage")
        return hand[select], a, b*h[:, None], h


def components(rows, idx):
    """Match the transitive split units, not just the unique question strings."""
    ids = np.arange(len(idx))
    seen = {}
    for i, (r, j) in enumerate(zip(rows, idx)):
        for token in (("q", r["question"]), ("g", j["group"]), ("i", r["sha"])):
            last = seen.setdefault(token, i)
            ids[ids == ids[i]] = ids[last]
    return ids


def run(source, previous, archive, early, out):
    from PIL import Image
    rows, idx, folds, part = plan(source)
    verify(archive, PREDICTIONS)
    jobs = checked(archive, "public.jsonl", "inputs.seal.json")
    require(digest(early) == load(archive/"inputs.seal.json")["upstream"][-1], "early inputs")
    old = load(early)["selected"]
    lookup = {r["id"]: r for r in read(DATA/"sources.jsonl")}
    for r in old+jobs:
        require(r["sha"] == lookup[r["id"]]["image_sha256"], "source mismatch")
    require(len(old) == 96 and len(jobs) == 264, "source totals")
    intersection = {i for i, j in enumerate(idx) if j["id"] in {v["id"] for v in jobs}}
    for key in MODELS:
        require(intersection == set(prior(previous, key, idx)[0]), "MQ8 mapping")
    sizes = {}
    for i in np.flatnonzero(np.isin(part, PARTS)):
        path = IMAGES/"images"/rows[i]["name"]
        require(digest(path) == rows[i]["sha"], "image bytes")
        with Image.open(path) as im:
            sizes[i] = im.size
            im.verify()
    clusters = components(rows, idx)
    result = {}
    for p in (*PARTS, "lower"):
        ix = np.flatnonzero(np.isin(part, LOWER) if p == "lower" else part == p)
        source_ids = {idx[i]["group"] for i in ix}
        tagsets = [tags(rows[i]["question"]) for i in ix]
        overlap = {}
        for name, records in (("early", old), ("mq8", jobs)):
            overlap[name] = dict(ids=len({idx[i]["id"] for i in ix} & {j["id"] for j in records}),
                                 groups=len(source_ids & {lookup[j["id"]]["source_group"] for j in records}),
                                 images=len({rows[i]["sha"] for i in ix} & {j["sha"] for j in records}))
        result[p] = dict(n=len(ix), sources=len(source_ids), images=len({rows[i]["sha"] for i in ix}),
                         verified_images=len([i for i in ix if min(sizes[i]) > 0]),
                         prompts=len({rows[i]["question"] for i in ix}), clusters=len(set(clusters[ix])),
                         folds=np.bincount(folds[ix]).tolist(), overlap=overlap,
                         keywords={k: sum(k in t for t in tagsets) for k in PATTERNS},
                         toe_and_shape=sum("toes_heel" in t and "shape" in t for t in tagsets),
                         subject_cue=sum(bool({"person_position", "attire"} & t) for t in tagsets))
    dump(out, dict(parts=result, mq16=MQ16, mq28=MQ28, mq8=PREDICTIONS, early=digest(early),
                   script=digest(Path(__file__)), protocol=digest(REPORT/"protocol.md")))
    print(out.resolve(), "MirrorQA train", result["lower"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "previous", "archive", "early", "out"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
