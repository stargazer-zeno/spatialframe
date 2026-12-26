"""Post-score MQ57 coverage audit. Never estimates missing hands or changes predictions.

python -B scripts/mq57_missing.py POSE SCORE NEW.json
Reports availability by anatomical order and the error cost of using direct answers.
"""
import argparse
from pathlib import Path
from collections import Counter
from mq16_fit import load, require
from mq8_data import digest, dump
from mq23_transfer import verify


def summary(joints, data):
    groups = {}
    for j, r in zip(joints, data, strict=True):
        require(j["i"] == r["i"], "position")
        count = sum(p[2] >= .5 for p in j["joints"][9:11])
        require((count == 2) == (r["pose"] >= 0), "other exclusions")
        for k in ("left_"+str(r["left"]), "confident_"+str(count),
                  "used" if count == 2 else "fallback"):
            c = groups.setdefault(k, Counter())
            c["n"] += 1
            c["available"] += int(count == 2)
            c["target_correct"] += int(r["target"] == r["action"])
            c["direct_correct"] += int(r["side"] == r["direct"])
            c["direct_right"] += int(r["direct"] == 1)
            c["side_right"] += r["side"]
            c["order_correct"] += int(r["left"] == r["pose"])
            c["direct_vs_target_different_correctness"] += int(
                (r["side"] == r["direct"]) != (r["target"] == r["action"]))
    return groups


def run(pose, score, out):
    verify(score, load(score/"seal.json")["files"])
    require(digest(pose/"joints.json") == load(pose/"seal.json")["joints"], "pose archive")
    result = {k: summary(load(pose/"joints.json"), load(score/(k+".json"))) for k in ("q4", "q8")}
    dump(out, result)
    for k, v in result.items():
        print(k, {g: (x["n"], x["target_correct"], x["direct_correct"]) for g, x in v.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("pose", "score", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
