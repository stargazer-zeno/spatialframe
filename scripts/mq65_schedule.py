"""Select MQ65 second views from the first score, two pose orders and geometry.

python -B scripts/mq65_schedule.py ROOT
Outputs ranked requests only. The scheduler never reads the response bank.
"""
import argparse
from pathlib import Path
import numpy as np

from mq16_fit import require
from mq61_score import array
import mq65_data
from mq65_data import KEYS, MODES, seal, check, digest

BUDGETS = (0, 32, 63, 126, 251)
ACTIONS = tuple("RZCXTVUW")


def order(score, sha):
    require(len(score) == len(set(sha)) == len(sha) and np.isfinite(score).all(), "schedule")
    ranked = np.lexsort((sha, abs(score)))
    random = np.random.default_rng(20261226).permutation(len(score))
    return np.argsort(ranked), np.argsort(random)


def second(j, h, g, valid, arm):
    """Return whether to relocate and the palette for the second request."""
    require(arm in ACTIONS and np.isin(j, (0, 1)).all() and np.isin(h, (-1, 1)).all() and
            np.isin(g, (-1, 0, 1)).all() and valid.dtype == bool and not np.any(valid & (g == 0)),
            "candidate mapping")
    relocate = valid & (arm in "CXTVW")
    if arm == "C":
        swap = ~relocate
    elif arm in "TVW":
        swap = ~relocate | (h == g)
    else:
        swap = np.ones_like(valid)
    return relocate, j ^ swap.astype(int)


def schedule(first, h, g, changed):
    ix, j = first["ix"], first["j"]
    np.testing.assert_array_equal(ix, np.flatnonzero(h))
    ranked, random = order(first["score"], first["sha"])
    plan = dict(rank=ranked, random=random, j=j, ix=ix, initial=first["score"])
    for arm in ACTIONS:
        move, color = second(j, h[ix], g[ix], changed[ix], arm)
        plan[arm] = 2*move.astype(int)+color
    return plan


def run(root):
    data = root/"data"
    check(data, mq65_data)
    c = array(data/"common.npz")
    out = root/"schedule"
    out.mkdir()
    for k in KEYS:
        for mode in MODES:
            name = k+"_"+mode+".npz"
            first = array(data/name)
            p = schedule(first, c["h"], c["g"], c["changed"])
            np.savez(out/name, **p)
            print(k, mode, "triggered", sum(p["rank"] < 63), "relocated",
                  sum((p["rank"] < 63) & (p["T"] >= 2)))
    seal(out, __file__, data=digest(data/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
