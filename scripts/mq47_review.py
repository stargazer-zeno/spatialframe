"""Verify MQ33/MQ39 capture, two MQ43 model outputs and blind decisions.

python -B scripts/mq47_review.py KIND MODE MQ16 MQ8 MQ30_FIT MQ42_STREAM
    MQ37_RUN MQ31_RUN MQ32_RUN METER CAPTURE RESPONSE NEW.json
No answer access, model forwards, automatic full run or scoring.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan
from mq43_decide import (BRANCHES, MODELS, binding, decisions, frozen, hand_binding,
                         hands, identity, lower_jobs, observations, thresholds)


def count(rows, jobs, mode):
    chosen = [r for r in rows if mode == "full" or r["pilot"]]
    require([r["i"] for r in chosen] == [j[0] for j in jobs], "row mismatch")
    views = tokens = longest = 0
    for r, (_, _, requests, slots) in zip(chosen, jobs):
        n = len(requests)
        require(r["inputs"][0] <= n <= r["inputs"][1] and n % 2 == 0, "outside input range")
        require({v for v in slots.values() if v is not None} == set(range(n//2-1)), "slot gap")
        expected = ["choice0", "choice1"]+[f"act{k}_{j}" for k in range(n//2-1) for j in (0, 1)]
        require([q[0] for q in requests] == expected, "view mismatch")
        lengths = r["lengths"][:2]+r["lengths"][2:]*(n//2-1)
        longest = max(longest, max(lengths))
        tokens += sum(lengths)
        views += n
    return dict(inputs=views, unpadded_tokens=tokens, longest=longest)


def verify_cost(info, inputs):
    keys = ("inference_seconds", "total_seconds", "peak_bytes")
    require(info["inputs"] == inputs and all(math.isfinite(info[k]) and info[k] > 0 for k in keys)
            and info["total_seconds"] >= info["inference_seconds"], "timing or inputs")


def verify_blind(seal, kind, mode):
    expected = {f"{b}_{k}.npz" for b in BRANCHES[kind] for k in MODELS}
    require(kind in ("hand", "lower") and mode in ("smoke", "full") and
            (seal["kind"], seal["mode"]) == (kind, mode) and seal["code"] == identity()
            and set(seal["files"]) == expected and seal["subject_verified"] is False
            and seal["fallback"] == "H", "incomplete blind seal")


def review(kind, mode, base, archive, fit, stream, prior, first, second, meter, capture, response):
    blind = response/"blind"
    seal = load(blind/"seal.json")
    verify_blind(seal, kind, mode)
    verify(blind, seal["files"])
    verify(meter, load(meter/"files.json"))
    public, idx, folds, _ = plan(base)
    if kind == "hand":
        actual, jobs, details = hands(base, archive, prior, capture)
    else:
        actual, jobs = lower_jobs(first, second, capture, public, idx)
        details = checked(capture, "diagnostics.jsonl", "seal.json")
    require(actual == mode and len(jobs) == (20 if mode == "smoke" else
                                           240 if kind == "hand" else 369), "capture mode")
    ids = np.array([job[0] for job in jobs])
    pins = dict(capture=digest(capture/"seal.json"))
    models, coverage = {}, {}
    for key in MODELS:
        inputs = count(load(meter/(key+".json"))[kind], jobs, mode)
        expected = (hand_binding if kind == "hand" else binding)(key, archive, capture, mode)
        obs, info = observations(kind, mode, jobs, details, expected, response/key)
        verify_cost(info, inputs["inputs"])
        pins[key] = info
        models[key] = dict(**info, **{k: inputs[k] for k in ("unpadded_tokens", "longest")})
        data, params = frozen(fit, key)
        table, _ = thresholds(stream, key, folds[data["index"][data["marked"]]])
        for name in BRANCHES[kind]:
            result = decisions(data, params, table, ids, folds, obs[name])
            with np.load(blind/(name+"_"+key+".npz"), allow_pickle=False) as f:
                require(set(f.files) == set(result) and
                        all(np.array_equal(f[k], v) for k, v in result.items()), "decision mismatch")
            available = int(np.count_nonzero(result["h"]))
            detail = dict(paired=available, fallback=len(jobs)-available)
            require(coverage.setdefault(name, detail) == detail, "geometry mismatch")
    require(pins == seal["inputs"], "mixed runs")
    meta = load(capture/"metadata.json")
    return dict(kind=kind, mode=mode, n=len(jobs), coverage=coverage, models=models,
                capture=pins["capture"], decisions=digest(blind/"seal.json"),
                tools={k: meta[k] for k in ("setup_seconds", "detection_seconds", "pose_seconds",
                                            "elapsed_seconds", "device")},
                subject_verified=False, scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("lower", "hand"))
    parser.add_argument("mode", choices=("smoke", "full"))
    for k in ("base", "archive", "fit", "stream", "prior", "first", "second", "meter",
              "capture", "response", "out"):
        parser.add_argument(k, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = review(**args)
    dump(out, result)
    print(result)
