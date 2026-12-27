"""Train MQ71 using only the MQ69 HICO source and seal both deployments.

python -B scripts/mq71_predict.py MQ69 NEW
Private outputs contain four sets of weights per model and all decision traces.
"""
import argparse
from pathlib import Path

import numpy as np

import mq71_agent
import mq71_data
from mq8_data import digest
from mq16_fit import require
from mq61_score import array
from mq64_data import archive
from mq69_data import KEYS
from mq69_replay import MODES, COHORTS
from mq70_predict import PINS
from mq71_agent import ARMS, LEARN, fit, deploy
from mq71_data import seal, check


def validate(old, root):
    for tag in ("data", "predictions"):
        archive(old/tag, PINS[tag])
    check(root/"geometry", mq71_data.__file__)


def run(old, root):
    validate(old, root)
    out = root/"predictions"
    out.mkdir()
    for k in KEYS:
        train = array(old/"data"/f"{k}_train.npz")
        g = array(root/"geometry/train.npz")
        fitset = {}
        for arm in LEARN:
            w, curve = fit(train, g, arm)
            fitset[arm], fitset[arm+"_loss"] = w, curve
            print(k, arm, round(curve[0], 5), round(curve[-1], 5))
        np.savez(out/f"{k}_weights.npz", **fitset)
        for tag in COHORTS:
            geom = array(root/"geometry"/(tag+".npz"))
            v = geom["valid"]
            bank = array(old/"data"/f"{k}_{tag}.npz")
            for mode in MODES:
                f = f"{k}_{tag}_{mode}.npz"
                prev = array(old/"predictions"/f)
                d = {}
                for arm in ARMS:
                    p, c = deploy(bank, geom, mode, arm, fitset)
                    d[arm], d[arm+"_calls"] = p, c
                    if arm != "F":
                        np.testing.assert_array_equal(p[~v], prev["R"][~v])
                        np.testing.assert_array_equal(c[~v], prev["R_calls"][~v])
                        np.testing.assert_array_equal(c.sum(0), prev["R_calls"].sum(0))
                    if arm in ("F", "R"):
                        np.testing.assert_array_equal(p, prev[arm])
                        np.testing.assert_array_equal(c, prev[arm+"_calls"])
                np.savez(out/f, **d)
                print(f, "eligible swaps", d["J_calls"][v, 1].sum(), "changed",
                      int(sum(d["J"] != d["R"])), "requests",
                      int(sum(d["J_calls"][:, 1] != d["R_calls"][:, 1])))
    seal(out, __file__, agent=digest(Path(mq71_agent.__file__)),
         geometry=digest(root/"geometry/seal.json"), data=PINS["data"],
         predictions=PINS["predictions"])


def sealed(old, root):
    validate(old, root)
    meta = check(root/"predictions", __file__)
    require(meta["agent"] == digest(Path(mq71_agent.__file__)) and
            meta["geometry"] == digest(root/"geometry/seal.json") and
            meta["data"] == PINS["data"] and meta["predictions"] == PINS["predictions"],
            "prediction provenance")
    expected = {f"{k}_{t}_{m}.npz" for k in KEYS for t in COHORTS for m in MODES}
    require(set(meta["files"]) == expected | {f"{k}_weights.npz" for k in KEYS}, "coverage")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
