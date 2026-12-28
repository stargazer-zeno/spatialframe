"""Seal MQ136 common-support policies and image-level bills before scoring.

python -B scripts/mq136_lock.py MQ132 MQ134 RUN SELECTION_SHA
Read frozen M and Q outputs and geometry. Only budget.json is public.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq134_score import sealed
from mq135_lock import LAST
import mq136_select as sel

ARMS = ("M", "P", "L", "U", "R", "Q", "E", "EL", "EU", "ER", "EQ")
KEYS = ("inputs", "q4", "q8", "frame_poses", "depth_views", "detection_images",
        "detection_categories", "crop_poses")
same = np.testing.assert_array_equal


def inputs(prior, previous, root, pin):
    s = root/"selected"
    meta = seal(s, pin)
    require(meta["plan"] == digest(sel.PLAN) and meta["code"] == digest(Path(sel.__file__))
            and meta["previous"] == sel.PRIOR and meta["last"] == sel.BEFORE and meta["depth"] == sel.DEPTH,
            "geometry version")
    d, v, _ = sealed(prior, previous, LAST)
    z = array(s/"observations.npz")
    same(z["ids"], d["ids"])
    same(z["direction"], d["eligible"] & (d["code"] == "depth"))
    require(np.isin(z["pol"], [-1, 0, 1]).all() and not z["exists"][z["direction"]].any(),
            "polarity or depth")
    return d, z, v, array(previous/"blind/charges.npz")


def policies(z):
    panels = sel.scopes(z)
    for extended in (False, True):
        mask = panels["extended" if extended else "main"]
        lower = np.where(panels["extra"], z["height"], z["low"])
        require(np.isin(lower[mask], [-1, 1]).all() and (z["box"][mask] > 0).all(), "invalid measurement")
        p = lower*z["pol"]
        for key, vote in (("P", p), ("L", lower), ("U", -lower), ("R", -p), ("Q", None)):
            arm = ("E" if key == "P" else "E"+key) if extended else key
            yield arm, mask, vote


def replay(d, z, v, bills):
    """Locate on all parsed queries, including those that will eventually fall back."""
    votes = {"M": v["M"]}
    costs = {"M": bills["M"]}
    scan = sel.scopes(z)["known"]
    measured = bills["M"].copy()
    measured[scan, 5] = 1
    measured[scan, 6] = d["categories"][scan]
    measured[scan, 7] = z["box"][scan] > 0
    for arm, mask, vote in policies(z):
        out = v["M"].copy()
        bill = measured.copy()
        require(not (mask & ~scan).any(), "unpaid detection")
        if vote is None:
            out[mask] = v["Q"][mask]
            bill[mask, :3] = bills["Q"][mask, :3]
            same(bill[mask], bills["Q"][mask])
        else:
            out[mask] = vote[mask, None]
            bill[mask, :3] = 0
        require(np.isin(out, [-1, 1]).all(), "missing answer")
        votes[arm], costs[arm] = out, bill
    return votes, costs


def summarize(costs, ix):
    return {k: dict(zip(KEYS, b[ix].sum(0).tolist(), strict=True)) for k, b in costs.items()}


def main(prior, previous, root, pin):
    d, z, v, bills = inputs(prior, previous, root, pin)
    votes, costs = replay(d, z, v, bills)
    groups = sel.scopes(z)
    budget = {k: summarize(costs, m) for k, m in dict(all=d["ids"] >= 0, **groups).items()
              if k in ("all", "direction", "main", "extra", "extended", "rest")}
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **votes)
    np.savez(out/"costs.npz", **costs)
    dump(out/"budget.json", budget)
    dump(out/"seal.json", dict(prior=LAST, selected=pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("votes.npz", "costs.npz", "budget.json")}))
    for k in ("M", "P", "Q", "E", "EQ"):
        print(k, budget["all"][k])
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
