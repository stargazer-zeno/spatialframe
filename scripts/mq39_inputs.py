"""Pinned hand cohort and code manifest for mq39_check and mq39_capture.

Only load selected pose fields from the prior decision archive.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import checked, digest
from mq16_fit import load
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq33_inputs import ensure, sources as previous
from mq37_source import positions
from mq39_track import REQUEST, STATES

PIN = "5b50711eee5d1bd91ff71af071ff15b795752f580f1fe18ec1c53ad15870d17b"
EXPECTED = {-1: 13, 1: 28, 0: 5, 2: 10, 3: 184}


def sources():
    root = Path(__file__).parent
    files = ("mq16_data", "mq16_fit", "mq23_transfer", "mq25_data", "mq25_fit",
             "mq30_data", "mq37_source", "mq39_inputs", "mq39_track", "mq39_capture",
             "mq39_check")
    return previous() | {f: digest(root/(f+".py")) for f in files} | {
        "design": digest(root.parent/"reports/mq39_hands/protocol.md")}


def rows(first, archive, prior, mode):
    ensure(mode in ("smoke", "full"), "mode")
    verify(prior, {"seal.json": PIN})
    verify(prior, load(prior/"seal.json")["files"])
    verify(prior, load(prior/"decisions.json")["files"])
    verify(archive, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    public, idx, _, parts = plan(first)
    src = {r["id"]: r for r in checked(archive, "public.jsonl", "inputs.seal.json")}
    pose = {r["id"]: r for r in checked(archive, "teacher.jsonl", "pose.seal.json")}
    ensure(len(src) == 264 and src.keys() == pose.keys(), "archive")
    ids = [i for i, j in enumerate(idx) if parts[i] == "hand" and j["id"] in src]
    ensure(len(ids) == 240 and len({public[i]["sha"] for i in ids}) == 240, "cohort")
    for name in ("q4", "q8"):
        with np.load(prior/(name+".npz"), allow_pickle=False) as saved:
            order = saved["index"].tolist()
            ensure(sorted(order) == ids, "prior membership")
            states, _ = positions(archive, idx, order, saved["h"])
            ensure(np.array_equal(states, saved["state"]), "prior states")
    by_id = dict(zip(order, states.tolist()))
    ensure(Counter(by_id.values()) == EXPECTED, "state counts")
    result, seen = [], Counter()
    for i in ids:
        key = idx[i]["id"]
        q, t = src[key], pose[key]
        ensure(all(public[i][k] == q[k] for k in ("question", "options", "sha")), "binding")
        state = STATES[by_id[i]]
        seen[state] += 1
        if mode == "full" or seen[state] <= 4:
            im = dict(name=public[i]["name"], sha=q["sha"], size=t["size"])
            result.append((i, im, t["joints"], REQUEST.copy()))
    ensure(len(result) == (240 if mode == "full" else 20), "selection")
    return result
