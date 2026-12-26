"""Capture RTMW poses on full frames and DINO boxes, or verify a sealed run.

From repo root: python -B scripts/mq33_capture.py smoke FIRST SECOND NEW --models DIR
Replace smoke with full after reviewing smoke. replay FIRST SECOND EXISTING needs
no GPU. FIRST, SECOND are MQ31/run and MQ32/run. Keep all artifacts private.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from mq8_data import digest, dump, read
from mq33_backends import Instruments, versions
from mq33_inputs import (ensure, image, rows, sources, UPSTREAM, verify_models,
                         WEIGHTS, REVISION)
from mq33_routing import analyze, regions, summary

FILES = ("raw.jsonl", "diagnostics.jsonl", "anonymous.jsonl", "coverage.json", "metadata.json")


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def measure(row, im, tools):
    i, meta, _, req = row
    names = ["person"] + ([req["noun"]] if req["noun"] else [])
    start = time.monotonic()
    detections = {name: tools.detect(im, name) for name in names}
    split = time.monotonic()
    boxes, _ = regions(req, detections, im.size)
    keypoints = tools.joints(im, boxes)
    return dict(i=i, sha=meta["sha"], det=detections, boxes=[list(b) for b in boxes],
                joints=keypoints, detector_seconds=split-start, pose_seconds=time.monotonic()-split)


def replay(first, second, folder):
    seal = json.loads((folder/"seal.json").read_bytes())
    ensure(seal["kind"] == "mq33-tools" and set(seal["files"]) == set(FILES), "not sealed")
    for f in FILES:
        ensure(digest(folder/f) == seal["files"][f], "file changed: "+f)
    meta = json.loads((folder/"metadata.json").read_bytes())
    ensure(meta["mode"] in ("smoke", "full") and meta["code"] == sources()
           and meta["weights"] == WEIGHTS and meta["upstream"] == list(UPSTREAM)
           and meta["model_forward"] is True, "source changed")
    items = rows(first, second, meta["mode"])
    raw, private, public = [read(folder/k) for k in FILES[:3]]
    ensure(len(items) == len(raw) == len(private) == len(public) == meta["count"], "incomplete")
    for row, record, a, p in zip(items, raw, private, public):
        anon, details = analyze(row, record)
        ensure(encode(anon) == encode(p) and encode(details) == encode(a), "replay mismatch")
    coverage = json.loads((folder/"coverage.json").read_bytes())
    ensure(coverage == summary(items, private), "counts changed")
    print(meta["mode"], len(items), "rows replayed; conditional positions only")


def capture(first, second, folder, mode, models):
    ensure(mode in ("smoke", "full") and models, "need mode and model root")
    ensure(os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
           and "," not in os.environ["CUDA_VISIBLE_DEVICES"], "set one assigned GPU")
    initial = sources()
    items = rows(first, second, mode)
    folder.mkdir()
    verify_models(models)
    begin = time.monotonic()
    tools = Instruments(models)
    loaded = time.monotonic()
    details = []
    det_time = pose_time = 0.
    with (folder/FILES[0]).open("x") as raw, (folder/FILES[1]).open("x") as info, (
            folder/FILES[2]).open("x") as anon:
        for n, row in enumerate(items, 1):
            with image(row[1]) as im:
                rec = measure(row, im, tools)
            print(encode(rec), file=raw, flush=True)
            public, private = analyze(row, rec)
            print(encode(public), file=anon, flush=True)
            print(encode(private), file=info, flush=True)
            details.append(private)
            det_time += rec["detector_seconds"]
            pose_time += rec["pose_seconds"]
            if n == len(items) or n % 20 == 0:
                print(n, len(items), "elapsed", round(time.monotonic()-begin, 2), flush=True)
    ensure(initial == sources(), "code changed during capture")
    dump(folder/"coverage.json", summary(items, details))
    dump(folder/"metadata.json", dict(
        mode=mode, model_forward=True, count=len(items), host=socket.gethostname(),
        device=tools.device, versions=versions(), seed=20261226, code=initial, upstream=UPSTREAM,
        revision=REVISION, weights=WEIGHTS, setup_seconds=loaded-begin, detection_seconds=det_time,
        pose_seconds=pose_time, elapsed_seconds=time.monotonic()-begin,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    dump(folder/"seal.json", dict(kind="mq33-tools", files={f: digest(folder/f) for f in FILES}))
    replay(first, second, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full", "replay"])
    for arg in ("first", "second", "folder"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.mode == "replay":
        replay(args.first, args.second, args.folder)
    else:
        capture(**vars(args))
