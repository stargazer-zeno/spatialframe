"""Post-score diagnostic for MQ131. Preserve side frequencies within each body part.

python -B scripts/mq131_bias.py MQ16 RUN AUDIT_SHA RESULT_SHA NEW_JSON
Use locked D predictions only. Output exact, descriptive matched comparisons.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq77_inputs import load
from mq77_policy import require
from mq101_audit import answers
from mq121_score import single_control
from mq129_audit import random_check
from mq131_score import frozen, PARTS
from mq131_select import MODELS


def control(pred, truth, part):
    require(len(pred) == len(truth) == len(part) and np.isin(pred, (-1, 1)).all(), "untied panel only")
    buckets = [np.flatnonzero(part == p) for p in sorted(set(part))]
    result = single_control(pred, truth, part)
    result.pop("counts")
    independent = random_check(truth, buckets, pred == 1)
    require(result["tail_ge"] == independent["tail_ge"] and
            abs(result["mean"]-independent["mean"]-result["left"]) < 1e-5, "exact check")
    return result


def main(source, root, pin, results, out):
    d, _ = frozen(root, pin)
    primary = load(root/"results.json", results)["panels"]["D"]
    y, _ = answers(source, d["ids"])
    report = {}
    for p in ("all", *PARTS):
        use = d["D"] if p == "all" else d["D"] & (d["part"] == p)
        old = primary["within" if p == "all" else "parts"]
        if p != "all":
            old = old[p]
        panel = {}
        for arm in ("N", "S", "E", "W", "H"):
            stats = [control(v, y[use], d["part"][use]) for v in d[arm][use].T]
            require([r["observed"] for r in stats] == old["scores"][arm]["correct"], "frozen count")
            panel[arm] = dict(zip(MODELS, stats, strict=True))
        report[p] = panel
    dump(out, report)
    print(report["foot"]["W"], report["all"]["W"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "pin", "results", "out"):
        cli.add_argument(name, type=str if name in ("pin", "results") else Path)
    main(**vars(cli.parse_args()))
