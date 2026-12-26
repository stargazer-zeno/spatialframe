"""Conditional hand crops on one assigned GPU or CPU-only replay.

Usage: python -B scripts/mq39_capture.py smoke MQ16 MQ8 MQ37_RUN NEW --models DIR
Use full after smoke review. Use replay with an existing capture and no models.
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
from mq33_capture import FILES, encode, measure
from mq33_inputs import ensure, image, verify_models, WEIGHTS, REVISION
from mq39_inputs import PIN, rows, sources
from mq39_track import analyze, summary


def replay(first, archive, prior, folder):
    seal = json.loads((folder/"seal.json").read_bytes())
    ensure(seal.get("kind") == "mq39-tools" and set(seal.get("files", ())) == set(FILES), "not sealed")
    for f in FILES:
        ensure(digest(folder/f) == seal["files"][f], "file changed: "+f)
    meta = json.loads((folder/"metadata.json").read_bytes())
    ensure(meta["mode"] in ("smoke", "full") and meta["code"] == sources()
           and meta["revision"] == REVISION and meta["weights"] == WEIGHTS and meta["upstream"] == PIN
           and meta["model_forward"] is True, "source changed")
    items = rows(first, archive, prior, meta["mode"])
    raw, private, public = [read(folder/k) for k in FILES[:3]]
    ensure(len(items) == len(raw) == len(private) == len(public) == meta["count"], "incomplete")
    for row, record, a, p in zip(items, raw, private, public):
        anon, details = analyze(row, record)
        ensure(encode(anon) == encode(p) and encode(details) == encode(a), "replay mismatch")
    coverage = json.loads((folder/"coverage.json").read_bytes())
    ensure(coverage == summary(private), "counts changed")
    print(meta["mode"], len(items), "rows replayed; conditional positions only")


def capture(first, archive, prior, folder, mode, models):
    ensure(mode in ("smoke", "full") and models, "need mode and model root")
    ensure(os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
           and "," not in os.environ["CUDA_VISIBLE_DEVICES"], "set one assigned GPU")
    initial = sources()
    items = rows(first, archive, prior, mode)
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
    dump(folder/"coverage.json", summary(details))
    dump(folder/"metadata.json", dict(
        mode=mode, model_forward=True, count=len(items), host=socket.gethostname(),
        device=tools.device, versions=versions(), seed=20261226, code=initial, upstream=PIN,
        revision=REVISION, weights=WEIGHTS, setup_seconds=loaded-begin, detection_seconds=det_time,
        pose_seconds=pose_time, elapsed_seconds=time.monotonic()-begin,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    dump(folder/"seal.json", dict(kind="mq39-tools", files={f: digest(folder/f) for f in FILES}))
    replay(first, archive, prior, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full", "replay"])
    for arg in ("first", "archive", "prior", "folder"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.mode == "replay":
        replay(args.first, args.archive, args.prior, args.folder)
    else:
        capture(**vars(args))
