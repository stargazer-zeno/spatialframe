"""Decompose MQ116 net changes into unresolved ties and changed binary answers.

python -B scripts/mq116_ties.py MQ16 BLIND SHA NEW_JSON
Descriptive sensitivity only. Ties are incorrect in all original scores.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq113_score import truth
from mq116_score import scopes, ALL
from mq116_inputs import PLAN
import mq116_decode as decoder


def transitions(old, new, y):
    """Rows are old, columns are new in the order correct, wrong side, tie."""
    encode = lambda p: np.where(p == 0, 2, (p != y).astype(int))
    matrix = np.zeros((3, 3), int)
    np.add.at(matrix, (encode(old), encode(new)), 1)
    return dict(matrix=matrix.tolist(), net_binary=int(matrix[1, 0]-matrix[0, 1]),
                net_ties=int(matrix[2, 0]-matrix[0, 2]), changed=int(sum(old != new)))


def summary(d, y, mask):
    row = {}
    for a in ("K", "S", "Q", "P", "V"):
        votes = np.array([d[k+"_"+a][mask] for k in ALL])
        missing = (votes == 0).any(axis=0)
        failures = (votes != y[mask]).all(axis=0)
        row[a] = dict(all_wrong_side=int(sum(failures & ~missing)),
                      all_failed_with_tie=int(sum(failures & missing)))
    contrasts = [("K", "V"), ("K", "S"), ("S", "V"), ("P", "V")]
    if "iv_V_L" in d:
        contrasts.extend([("S", "V_L"), ("S", "V_N")])
    for old, new in contrasts:
        row[new+"-"+old] = transitions(d["iv_"+old][mask], d["iv_"+new][mask], y[mask])
    return row


def main(source, blind, pin, out):
    require(not out.exists(), "existing sensitivity")
    info = seal(blind, pin)
    require(info["code"] == digest(Path(decoder.__file__)) and info["plan"] == digest(PLAN), "drift")
    d = array(blind/"decisions.npz")
    y = truth(source, d)
    panels = {k: summary(d, y, mask) for k, mask in scopes(d).items()}
    dump(out, dict(blind=pin, code=digest(Path(__file__)), order=["correct", "wrong_side", "tie"],
                   analysis="posthoc", panels=panels))
    print(panels["all"]["V-S"], panels["all"]["V-K"], digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("blind", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
