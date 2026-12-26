"""Replay only preselected second queries, then seal all MQ64 decisions.

python -B scripts/mq64_route.py MQ61 MQ62 MQ63 ROOT
Consumes locked rankings. Recovered full-F control is checked against MQ63.
"""
import argparse
from pathlib import Path
import numpy as np

from mq16_fit import require
from mq61_score import array
from mq63_predict import route, PREVIOUS
from mq64_data import check, archive, digest, seal, SOURCE, DECISIONS
import mq64_data
import mq64_learn
from mq64_learn import KEYS, METHODS, BUDGETS, MODES


def masks(plan):
    n = len(plan["risk"])
    out = {}
    for k in METHODS:
        rank = plan[k+"_rank"]
        require(np.array_equal(np.sort(rank), np.arange(n)) and np.isfinite(plan[k]).all(), "rank")
        for b in BUDGETS:
            out[k+str(b)] = rank < b
    out["Ponline"] = plan["risk"] >= .1
    return out


def supplement(initial, d, j, mask, query):
    """query(indices, palette) returns only the requested new responses."""
    ix = np.flatnonzero(mask)
    value = initial.copy()
    if len(ix):
        second = query(ix, 1-j[ix])
        require(second.shape == ix.shape and np.isfinite(second).all(), "oracle response")
        value[ix] = (d[ix]-second)*(1-2*j[ix])/2
    return value


def run(prior, direct, capture, root):
    data, folder = root/"data", root/"plan"
    check(data, mq64_data)
    require(check(folder, mq64_learn)["data"] == digest(data/"seal.json"), "schedule")
    archive(prior/"input", SOURCE)
    archive(direct/"predictions", PREVIOUS)
    archive(capture/"predictions", DECISIONS)
    state = array(prior/"input/target.npz")
    require(sum(state["state"] == 3) == 184 and sum(abs(state["state"]) == 1) == 41, "routing")
    out = root/"predictions"
    out.mkdir()
    for key in KEYS:
        fallback = array(direct/"predictions"/(key+"_high.npz"))
        true_f = array(capture/"predictions"/(key+"_side.npz"))["F"]
        held = array(data/(key+"_held.npz"))
        oracle = held["d"]
        for mode in MODES:
            name = key+"_"+mode+".npz"
            first, plan = array(data/name), array(folder/name)
            d, j = first["d"], first["j"]
            np.testing.assert_array_equal(first["sha"], held["sha"])
            np.testing.assert_array_equal(d, oracle[np.arange(len(j)), j])
            outp = {}
            for arm, mask in masks(plan).items():
                val = supplement(plan[arm[0]], d, j, mask, lambda ix, other: oracle[ix, other])
                pred = route(val, state["state"], state["h"], fallback["D"])
                if mask.all():
                    np.testing.assert_array_equal(true_f, pred)
                outp[arm] = pred
            outp.update(F=true_f, raw=fallback["D"], base=fallback["B"])
            require(all(p.shape == (240,) and np.isin(p, [-1, 0, 1]).all() for p in outp.values()),
                    "prediction coverage")
            np.savez(out/name, **outp)
            print(key, mode, len(outp), "sealed policies", len(d), "dual")
    seal(out, __file__, plan=digest(folder/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "direct", "capture", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
