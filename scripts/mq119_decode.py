"""Freeze MQ119 answers and token budgets without reference objects or labels.

python -B scripts/mq119_decode.py SELECTED PIN MQ118 NEW
Only budget.json is aggregate. Keep votes and row masks private.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
import mq119_select as select

ARMS = ("S", "G", "F", "R", "L", "B", "T", "C")
DIRECT = ("R", "L", "C")
DETECT = ("G", "F", "R", "L", "B", "T")


def construct(old, rows):
    d = {k: old[k] for k in ("S", "D", "S_tokens", "D_tokens", "single", "name", "panel", "state", "sha")}
    for k in ("name", "panel", "state", "sha"):
        np.testing.assert_array_equal(d[k], [r[k] for r in rows])
    d.update({k: np.array([r[k] for r in rows])
              for k in ("kind", "tier", "review", "low", "wide", "selected")})
    d["eligible"] = d["tier"] >= 0
    d["conflict"] = d["kind"] == "conflict"
    d["query"] = d["single"] & ~np.isin(d["kind"], ("outside", "same_x"))
    one = d["single"]
    require(np.array_equal(one, abs(d["state"]) == 1)
            and (d["S"][one] == d["state"][one, None]).all()
            and not d["S_tokens"][one].any() and (d["D_tokens"] > 0).all(), "single baseline")
    require(not (d["review"] & ~d["conflict"]).any() and not
            ((d["low"] | d["wide"] | d["conflict"]) & ~d["eligible"]).any(), "review scope")
    for arm, field in zip(ARMS[1:], ("conflict", "wide", "review", "low", "review", "low", "selected"),
                          strict=True):
        mask = d[field][:, None]
        d[arm] = np.where(mask, d["D"] if arm in DIRECT else -d["S"], d["S"])
        d[arm+"_tokens"] = (np.where(mask, d["D_tokens"], d["S_tokens"])
                            if arm in DIRECT else d["S_tokens"])
    for k in ("C", "C_tokens"):
        np.testing.assert_array_equal(d[k], old[k])
    return d


def budgets(d, mask):
    result = {}
    for arm in ARMS:
        tokens = d[arm+"_tokens"][mask]
        n = 2*(tokens > 0).sum(0)
        require(n[0] == n[1], "input parity")
        result[arm] = dict(inputs=int(n[0]), tokens=tokens.sum(0).tolist(),
                           detector=int(d["query"][mask].sum()) if arm in DETECT else 0,
                           changes=(d[arm][mask] != d["S"][mask]).sum(0).tolist())
    k = int(d["review"][mask].sum())
    require(result["R"]["inputs"] == result["L"]["inputs"] == result["S"]["inputs"] + 2*k
            and result["R"]["inputs"] <= result["C"]["inputs"]
            and result["G"]["changes"] == result["F"]["changes"], "matched budgets")
    return result


def main(root, pin, previous, out):
    info = seal(root, pin)
    require(info["code"] == digest(Path(select.__file__)) and info["plan"] == digest(select.PLAN)
            and info["inputs"] == select.SELECTION, "selection provenance")
    old = seal(previous/"blind", select.VOTES)
    require(old["selected"] == info["inputs"], "input seal")
    d = construct(array(previous/"blind/votes.npz"), load(root/"rows.json"))
    bill = {p: budgets(d, d["panel"] == p) for p in select.PANELS}
    bill["all"] = budgets(d, np.ones(len(d["panel"]), bool))
    out.mkdir()
    np.savez(out/"votes.npz", **d)
    dump(out/"budget.json", bill)
    dump(out/"seal.json", dict(selected=pin, plan=info["plan"], code=digest(Path(__file__)),
                               capture=select.VOTES, versions=old["versions"],
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(bill["all"], digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "root pin previous out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
