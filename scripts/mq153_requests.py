"""Prepare a 12-image MirrorQA training-only detector probe.

python -B scripts/mq153_requests.py RUNS NEW
Writes a sealed noun request manifest and separate pose diagnostics, no answers.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

from mq8_data import checked, digest, dump, pair
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq33_inputs import image
from mq61_score import array
from mq72_agent import parse
from mq77_inputs import load
from mq77_policy import require
from mq101_audit import PINS
from mq151_data import run

PLAN = Path(__file__).resolve().parents[1]/"reports/mq153_native/probe.md"
ROUTES = "f0ca0057a7d1cbc15a234c83168d8395375c518c94e1d52fdc7ba7f872e6e86f"
END = re.compile(r"\b(?:hold|holds|held|holding|carrying|grasping)\s+(?:the|an?|his|her)\s+"
                 r"([a-z]+(?: [a-z]+){0,2}?)(?: with)?(?: in the picture)?\?$")


def phrase(text):
    q = " ".join(text.lower().split())
    if not q.startswith("which hand ") or re.search(r"\b(?:not|never|without|no|nothing|anything)\b", q):
        return None
    match = END.search(q)
    if not match or re.search(r"\b(?:with|below|girl|hand|anything|up|left|right)\b", match[1]):
        return None
    return match[1]


def hand_boxes(t):
    points, order = pair(t["joints"], *t["size"])
    require(order == t["left_index"] and t["evidence_verified"] is False, "pose identity")
    if not points:
        return []
    w, h = t["size"]
    result = []
    for slot in (order, 1-order):
        start = 91+21*slot
        valid = [(x, y) for x, y, c in t["joints"][start:start+21]
                 if c >= .5 and 0 <= x < w and 0 <= y < h]
        if len(valid) < 5:
            return []
        xs, ys = zip(*valid)
        if min(xs) >= max(xs) or min(ys) >= max(ys):
            return []
        result.append([min(xs), min(ys), max(xs), max(ys)])
    return result


def prepare(root, out):
    public, idx, folds, part = plan(run(root, "16_body"))
    base = run(root, "69_agent")/"data"
    meta = load(base/"seal.json", PINS["body"])
    verify(base, {"meta.npz": meta["files"]["meta.npz"]})
    ids = sorted(array(base/"meta.npz")["ids"].tolist())
    routes = load(run(root, "151_binding")/"a/inputs/routes.json", ROUTES)
    teacher, = root.glob("*_mirrorqa_teacher")
    verify(teacher, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    poses = {r["id"]: r for r in checked(teacher, "teacher.jsonl", "pose.seal.json")}
    require(len(poses) == 264 and len(set(ids)) == len(ids) == len(routes) == 609, "training records")
    counts, available, selected = Counter(), Counter(), Counter()
    requests, private = [], []
    for i, route in zip(ids, routes, strict=True):
        if part[i] != "hand":
            continue
        counts["hand"] += 1
        raw, fold = public[i], int(folds[i])
        if parse(raw["question"]) != "object":
            continue
        counts["object"] += 1
        original = route["kind"] == "original"
        counts["original_object"] += int(original)
        noun = phrase(raw["question"])
        if not noun:
            continue
        counts["parsed"] += 1
        if not original:
            continue
        available[fold] += 1
        t = poses[idx[i]["id"]]
        hands = hand_boxes(t)
        counts["dual"] += int(bool(hands))
        if selected[fold] == 3:
            continue
        request = dict(name=raw["name"], sha=raw["sha"], size=t["size"], noun=noun)
        image(request).close()
        requests.append(request)
        private.append(dict(sha=raw["sha"], boxes=hands, fold=fold, row=i))
        selected[fold] += 1
    require((counts["hand"], counts["object"], counts["original_object"]) == (240, 178, 132),
            "historical support")
    require(selected == Counter({i: 3 for i in range(4)}) and len({r["sha"] for r in requests}) == 12
            and len({idx[r["row"]]["group"] for r in private}) == 12, "fixed probe")
    out.mkdir()
    dump(out/"input.json", requests)
    dump(out/"poses.json", private)
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)), counts=counts,
                               eligible=available, sample=selected, evidence_verified=False,
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(counts, available, selected, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    prepare(a.root, a.out)
