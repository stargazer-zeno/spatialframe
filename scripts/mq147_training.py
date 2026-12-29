"""Measure possible Full minus M changes on two disjoint training archives.

python -B scripts/mq147_training.py MQ141 RUN141 MQ146 RUN146 RECEIPT SHA OUT
Writes counts only. No reference answers, synthetic or otherwise.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import dump
from mq77_inputs import seal, load
from mq77_policy import require
from mq139_contract import potential
from mq139_inventory import pinned
from mq141_preflight import frozen
from mq143_smoke import SAMPLE
from mq144_inputs import REVIEW
from mq145_pairs import MODELS, validate
from mq147_receipt import limits, snapshot, panels


def describe(rows, files):
    table = {}
    for model, submissions in files.items():
        validate(rows, submissions)
        counts = Counter()
        for i, r in enumerate(rows):
            a, b = (submissions[k]["original"][i]["prediction"] for k in ("Full", "M"))
            if a != b:
                counts[potential(r["question"], r["part"])] += 1
        table[model] = counts
    return dict(questions=len(rows), limits=limits(rows, files), changed_original=table)


def main(old, first, base, run, receipt, pin, out):
    rows = frozen(old / "inputs", SAMPLE)
    require(seal(first / "review", REVIEW)["sample"] == SAMPLE, "first archive")
    files = {k: load(first / "review" / (k + ".json"))["submissions"] for k in MODELS}
    other, evidence = snapshot("smoke", base, run)
    pinned(receipt / "receipt.json", pin)
    check = load(receipt / "receipt.json")
    require(check["snapshot"] == evidence and len(rows) == 21 and
            not {x["sha"] for x in rows}.intersection(x["sha"] for x in other), "training archives")
    recent, _ = panels(receipt / "replay", other, "smoke", evidence["stages"]["review"])
    require(limits(other, recent) == check["limits"], "smoke limits")
    require(not out.exists(), "existing output")
    dump(out, dict(scored=False, split="train", earlier=describe(rows, files), smoke=describe(other, recent)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "first", "base", "run", "receipt"):
        p.add_argument(name, type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
