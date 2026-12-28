"""Diagnose existing MQ118 error coverage without changing decisions.

python -B scripts/mq118_opportunity.py MQ90 RUN RESULTS_SHA NEW_JSON
Post-hoc report only. Randomize within original panels and within panel / noun.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, MODELS
from mq77_policy import require
from mq114_audit import counts
from mq118_score import frozen, truth

PLAN = Path(__file__).resolve().parents[1]/"reports/mq118_wrist/diagnosis.md"


def tally(pool, pick, change):
    x = change[pool]
    kept = change[pool & pick]
    return dict(pool=int(sum(x)), selected=int(sum(kept)), remaining=int(sum(x)-sum(kept)))


def conditional(groups, pick, values):
    mass = counts(groups, values, pick)
    total = sum(mass.values())
    obs = int(sum(values[pick]))
    require(mass[obs] > 0, "conditional list")
    return dict(assignments=str(total), observed=obs, mean=round(sum(k*n for k, n in mass.items())/total, 6),
                tail_le=round(sum(n for k, n in mass.items() if k <= obs)/total, 8),
                tail_ge=round(sum(n for k, n in mass.items() if k >= obs)/total, 8))


def analyze(pool, d, y, by_name):
    pick = d["selected"] & pool
    cells = defaultdict(list)
    for i in np.flatnonzero(pool):
        cells[d["panel"][i], d["name"][i] if by_name else ""].append(int(i))
    groups = list(cells.values())
    active = [g for g in groups if 0 < sum(pick[g]) < len(g)]
    correct = d["S"][:, 0] == y
    require(np.array_equal(correct[pool], (d["S"][:, 1] == y)[pool]), "shared output")
    result = dict(n=int(sum(pool)), selected=int(sum(pick)), strata=len(groups),
                  movable_strata=len(active), movable_selected=int(sum(sum(pick[g]) for g in active)),
                  original_errors=tally(pool, pick, ~correct),
                  error_selection=conditional(groups, pick, (~correct).astype(int)))
    for j, key in enumerate(MODELS):
        final = d["D"][:, j] == y
        result[key] = dict(gain=tally(pool, pick, ~correct & final), harm=tally(pool, pick, correct & ~final),
                           net=conditional(groups, pick, final.astype(int)-correct))
    return result


def main(root, run, pin, out):
    require(not out.exists(), "existing diagnostic")
    results = load(run/"results.json", pin)
    d, rows = frozen(run, results["blind"])
    y = truth(root, d, rows)
    report = {}
    for name in ("all", "source", "transfer", "crossed"):
        pool = d["single"] & ((d["panel"] == name) | (name == "all"))
        row = {k: analyze(pool, d, y, k == "noun") for k in ("panel", "noun")}
        for m in MODELS:
            ref = results["panels"][name]["random"]["C-S"][m]
            obs = row["panel"][m]["net"]
            require((ref["actual"], ref["mean"], ref["tail_ge"]) ==
                    (obs["observed"], obs["mean"], obs["tail_ge"]), "allocation")
        report[name] = row
    dump(out, dict(analysis="posthoc", plan=digest(PLAN), code=digest(Path(__file__)),
                   results=pin, panels=report))
    print(report["all"]["panel"]["original_errors"], report["all"]["noun"]["movable_selected"])
    print(digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
