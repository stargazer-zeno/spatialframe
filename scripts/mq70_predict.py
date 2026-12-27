"""Exchange frozen MQ69 policy heads. No evaluation answers are decoded here.

python -B scripts/mq70_predict.py MQ69 NEW
Writes private predictions, requests and accepted replacements to NEW/predictions.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

import mq69_agent
import mq69_replay
from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq61_score import array
from mq64_data import archive
from mq69_agent import DIMS, SEEDS
from mq69_replay import COHORTS, MODES, policy

PROTO = Path(__file__).resolve().parents[1]/"reports/mq70_transfer/protocol.md"
PINS = {"data": "af319db0bb3b7c16bf870a5e9a97bde1429a97ac0eb8c60bc7b2113877090b67",
        "fit": "05bc74420de74e0311d521358b2729f02c2c38d97bbdff9dd8517be6857ecdb6",
        "predictions": "df5c869431abcb00c208915946e72133607eb4bd689d62891822a24d3fd9f50b"}
OTHER = {"q4": "q8", "q8": "q4"}
CROSS = tuple(map("".join, product("NX", repeat=3)))
FIELDS = ("", "_calls", "_direct")


def provenance():
    return dict(sources=PINS, protocol=digest(PROTO),
                code=[digest(Path(f)) for f in (__file__, mq69_agent.__file__, mq69_replay.__file__)])


def validate(old, root):
    meta = load(root/"predictions/seal.json")
    require(meta["version"] == provenance(), "frozen implementation")
    for name, pin in PINS.items():
        archive(old/name, pin)
    verify(root/"predictions", meta["files"])
    expected = {f"{k}_{c}_{m}.npz" for k in OTHER for c in COHORTS for m in MODES}
    require(set(meta["files"]) == expected, "prediction coverage")


def programs(native, cross, mode):
    """Values are (MQ69 policy family, weights). N and X differ only by fit."""
    require(mode in MODES, "mode")
    fits = {"N": native, "X": cross}
    heads = {k: np.split(v["O"].mean(0), np.cumsum(DIMS)[:-1]) for k, v in fits.items()}
    out = {}
    for code in CROSS:
        w = np.concatenate([heads[t][i] for i, t in enumerate(code)])
        out[code] = ("O", w)
        if code.endswith("N"):
            for suffix, s in (("always", 1), ("never", -1)):
                v = w.copy()
                v[-DIMS[2]:] = [s, 0, 0, 0, 0]
                out[code[:2]+suffix] = ("O", v)
    for k in ("C", "R"):
        out[k] = (k, out["NNN"][1])
    for k, fit in fits.items():
        out["K" if k == "N" else "KX"] = ("K", fit["K"].mean(0))
        if mode == "hash":
            for i, seed in enumerate(SEEDS):
                out[k+str(seed)] = ("O", fit["O"][i])
    return out


def predict(bank, specs, prev, mode):
    require(set(bank) == {"h", "j", "single", "screen", "direct"}, "observation schema")
    out = {}
    for name, (arm, w) in specs.items():
        for field, a in zip(FIELDS, policy(bank, mode, arm, w)):
            out[name+field] = a
    for name, ref in (("NNN", "O"), ("K", "K"), ("R", "R"), ("C", "C")):
        for s in FIELDS:
            np.testing.assert_array_equal(out[name+s], prev[ref+s])
    return out


def run(old, root):
    for name, pin in PINS.items():
        archive(old/name, pin)
    out = root/"predictions"
    out.mkdir()
    fits = {k: array(old/"fit"/(k+".npz")) for k in OTHER}
    for k, other in OTHER.items():
        for tag in COHORTS:
            bank = array(old/"data"/f"{k}_{tag}.npz")
            for mode in MODES:
                filename = f"{k}_{tag}_{mode}.npz"
                specs = programs(fits[k], fits[other], mode)
                d = predict(bank, specs, array(old/"predictions"/filename), mode)
                np.savez(out/filename, **d)
                print(filename, len(specs), len({d[x].tobytes() for x in specs}),
                      len({(d[x+"_calls"].tobytes(), d[x+"_direct"].tobytes()) for x in specs}))
    dump(out/"seal.json", dict(version=provenance(),
         files={f.name: digest(f) for f in out.glob("*.npz")}))
    validate(old, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
