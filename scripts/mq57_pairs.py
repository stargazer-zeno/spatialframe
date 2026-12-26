"""MQ57 descriptive consistency across the four training photos of each noun.

python -B scripts/mq57_pairs.py SCORE NEW.json
Different photographs within a noun group are not interventions on one scene.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq57_panel import CELLS


def groups(rows):
    for j in range(0, len(rows), 4):
        block = rows[j:j+4]
        require(len(set(x["noun"] for x in block)) == 1 and
                [(x["target"], x["left"]) for x in block] == list(CELLS), "group order")
    report = {}
    for k, truth in (("action", "target"), ("boxed", "target"), ("nearest", "target"),
                     ("pose", "left"), ("identity", "left"), ("direct", "side"),
                     ("composed", "side")):
        def predict(x):
            if k != "composed":
                return x[k]
            if min(x["action"], x["pose"]) < 0:
                return x["direct"]
            return x["action"] ^ x["pose"]
        hit = np.array([predict(x) == x[truth] for x in rows]).reshape(-1, 2, 2)
        report[k] = dict(all_four=int(hit.all(axis=(1, 2)).sum()),
                         change_action=int(hit.all(axis=1).sum()),
                         change_order=int(hit.all(axis=2).sum()),
                         correct_by_cell=hit.sum(axis=0).tolist())
    return report


def run(score, out):
    verify(score, load(score/"seal.json")["files"])
    result = {k: groups(load(score/(k+".json"))) for k in ("q4", "q8")}
    dump(out, result)
    print({k: v["composed"] for k, v in result.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("score", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
