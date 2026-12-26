"""Fit frozen-feature MQ56 heads after both capture and split checks.

python -B scripts/mq56_fit.py BASE ARCHIVE GRID INPUT MQ55 AUDIT.json NEW
Predictions and fitted parameters stay local. No validation or test access.
"""
import argparse
from pathlib import Path
import time
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq30_data import labels, LOWER, plan
from mq56_input import PIN, both
from mq56_heads import ARMS, cross


def identity():
    p = Path(__file__).parent
    return {k: digest(p/k) for k in ("mq56_fit.py", "mq56_input.py", "mq56_heads.py",
        "mq53_fit.py", "mq30_data.py", "mq25_score.py", "../reports/mq56_learn/protocol.md")}


def run(base, archive, grid, inputs, root, audit, out):
    start = time.monotonic()
    before = identity()
    data, summary = both(base, archive, grid, inputs, root)
    require(summary == load(audit), "input audit")
    out.mkdir()
    idx = plan(base)[1]
    y = labels(idx, ("hand",))+labels(idx, LOWER)
    result = {}
    for key, bank in data.items():
        begin = time.monotonic()
        truth = y[bank["ids"]]
        require(np.isin(truth, [-1, 1]).all(), "coverage")
        pred, scores, weights, config = cross(bank, truth)
        seconds = time.monotonic()-begin
        np.savez(out/(key+".npz"), ids=bank["ids"], valid=bank["valid"], h=bank["h"], **pred,
                 **{"score_"+k: scores[k] for k in ARMS})
        np.savez(out/(key+"_weights.npz"), **weights)
        result[key] = dict(folds=config, seconds=seconds, dimensions=bank["x"].shape[-1],
            training_observations=int(bank["valid"].sum())*8,
            inference_per_eligible=2, new_model_calls=0)
        print(key, round(seconds, 3), "seconds", len(weights), "arrays", flush=True)
    require(identity() == before, "code drift")
    dump(out/"cost.json", dict(models=result, total_seconds=time.monotonic()-start))
    dump(out/"seal.json", dict(version=before, archive=PIN, audit=digest(audit),
         files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "grid", "inputs", "root", "audit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
