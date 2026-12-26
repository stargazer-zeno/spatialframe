"""Post-score MQ55 diagnostic of evidence lost by subtracting shifted scores.

python -B scripts/mq55_retention.py BASE SCORE NEW.json
Count the base and shifted decision patterns on all eligible original questions.
Never fit a weight or change the primary gates.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan, labels, LOWER


def table(real, moved, sub, y):
    require(real.shape == moved.shape == sub.shape == y.shape and y.ndim == 1
            and all(np.isin(v, [-1, 1]).all() for v in (real, moved, sub, y)), "ties need separate analysis")
    require((sub[real != moved] == real[real != moved]).all(), "opposite sign subtraction")
    a, b = real == y, moved == y
    cells = {"both": a & b, "original_only": a & ~b, "moved_only": ~a & b, "neither": ~a & ~b}
    return {k: dict(n=int(m.sum()), sub_correct=int((sub[m] == y[m]).sum()))
            for k, m in cells.items()}


def run(base, score, output):
    verify(score, load(score/"seal.json")["files"])
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    results = {}
    for key in ("q4", "q8"):
        with np.load(score/(key+".npz"), allow_pickle=False) as f:
            move = f["dy"] != 0
            y = truth[f["ids"][move]]
            raw = f["raw"][move]
            results[key] = table(raw[:, 0], raw[:, 2], f["delta"][move], y)
        totals = load(score/"results.json")["models"][key]["subsets"]["shift"]["correct"]
        cells = results[key]
        require(sum(v["n"] for v in cells.values()) == 404 and
                sum(v["sub_correct"] for v in cells.values()) == totals["delta"] and
                cells["both"]["n"]+cells["original_only"]["n"] == totals["raw"][0] and
                cells["both"]["n"]+cells["moved_only"]["n"] == totals["raw"][2], "inconsistent counts")
        print(key, results[key])
    dump(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "score", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
