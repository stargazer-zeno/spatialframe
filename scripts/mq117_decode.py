"""Bind MQ117 selections to frozen MQ116 model observations before scoring.

python -B scripts/mq117_decode.py SELECTED PIN MQ116 NEW
Writes sealed private decisions and aggregate costs. No answer access.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
import mq117_select as select

MODELS = ("q4", "q8", "iv")
ARMS = ("K", "V", "P", "A", "C", "B")
CHECKS = ("A", "C", "B")
same = np.testing.assert_array_equal


def combine(d, old):
    pool = d["side"] != 0
    for name in ("ids", "group", "part", "gap", "side", "question"):
        same(d[name], old[name])
    same(d["B"], pool & d["question"])
    for m in MODELS:
        full = old["D" if m == "iv" else m+"_D"]
        d[m+"_D"] = full
        for arm in ("K", "V", "P"):
            d[m+"_"+arm] = old[m+"_"+arm]
        v = d[m+"_V"]
        same(v[pool], d["side"][pool])
        same(full[pool], d[m+"_K"][pool])
        same(v[~d["B"]], d[m+"_P"][~d["B"]])
        for a in CHECKS:
            require(not np.any(d[a] & ~pool) and sum(d[a]) == 13, "membership")
            d[m+"_"+a] = np.where(d[a], full, v)
    for key in ("cost_D", "cost_restore", "tiles"):
        d[key] = old[key]


def increment(d, use):
    tile = float(d["tiles"] @ use)
    return dict(inputs=2*float(sum(use)), encoded_tiles=tile, tiles=tile*2,
                tokens=float(d["cost_D"] @ use))


def costs(d, prev):
    out = {m: {a: prev[m][a] for a in ("V", "P", "K")} for m in MODELS}
    random = np.zeros(len(d["ids"]))
    for part in select.PARTS:
        mask = (d["part"] == part) & (d["side"] != 0)
        n = select.QUOTA[part]
        require(all(sum(mask & d[a]) == n for a in CHECKS), "stratum")
        random[mask] = n/sum(mask)
    for a in CHECKS+("random_mean",):
        extra = increment(d, random if a == "random_mean" else d[a])
        require(abs(extra["inputs"]-26.) < 1e-9, "budget")
        for m in ("q4", "q8"):
            require(out[m]["V"]+26 == out[m]["P"], "sequence count")
            out[m][a] = out[m]["P"]
        report = {k: out["iv"]["V"][k]+v for k, v in extra.items()}
        out["iv"][a] = {k: round(v, 4) if a == "random_mean" else int(v) for k, v in report.items()}
    old, new, mask = out["iv"]["V"], out["iv"]["P"], d["B"]
    require(old["inputs"]+26 == new["inputs"] and
            old["tokens"]+sum(d["cost_restore"][mask]) == new["tokens"] and
            old["encoded_tiles"]+2*sum(d["tiles"][mask]) == new["encoded_tiles"], "original paired budget")
    return out


def main(root, pin, last, out):
    meta = seal(root, pin)
    require(meta["plan"] == digest(select.PLAN) and meta["code"] == digest(Path(select.__file__)),
            "stale selection")
    require(seal(last/"blind", select.OLD)["views"] == select.VIEWS, "old views")
    old = array(last/"blind/decisions.npz")
    d = array(root/"routes.npz")
    combine(d, old)
    budget = costs(d, load(last/"blind/budget.json")["budgets"])
    changes = {m: {a: int(sum(d[m+"_"+a] != d[m+"_V"])) for a in CHECKS+("P",)} for m in MODELS}
    out.mkdir()
    np.savez(out/"votes.npz", **d)
    dump(out/"budget.json", dict(budgets=budget, changed_from_V=changes))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(select.PLAN), selection=pin,
                               previous=select.OLD, files={p.name: digest(p) for p in out.iterdir()}))
    print(changes, budget["iv"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    cli.add_argument("last", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
