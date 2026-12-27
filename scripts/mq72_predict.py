"""Seal MQ72 programs and decisions before loading labels.

python -B scripts/mq72_predict.py MQ69 NEW
Only the original R, D and F predictions, identities and action masks are reused.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

import mq72_agent
import mq72_observe
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq61_score import array
from mq64_data import archive
from mq69_replay import policy
from mq70_predict import PINS
from mq72_observe import PARTS
from mq72_agent import programs, answer, groups, possible

PROTO = Path(__file__).resolve().parents[1]/"reports/mq72_program/protocol.md"
ARMS = ("P", "M", "H", "W", "S")
MODELS = ("q4", "q8")


def validate(old, root):
    for tag in ("data", "predictions"):
        archive(old/tag, PINS[tag])
    obs = root/"observe"
    s = load(obs/"seal.json")
    verify(obs, s["files"])
    require(s["code"] == digest(Path(mq72_observe.__file__)), "observation code")
    return dict(inputs=PINS, features=digest(obs/"seal.json"), protocol=digest(PROTO),
                code=digest(Path(__file__)), agent=digest(Path(mq72_agent.__file__)))


def sealed(old, root):
    out = root/"predictions"
    s = load(out/"seal.json")
    require(s["version"] == validate(old, root), "frozen version")
    verify(out, s["files"])
    require(set(s["files"]) == {"q4.npz", "q8.npz", "programs.npz", "scope.json"}, "manifest")


def run(old, root):
    version = validate(old, root)
    bank = array(root/"observe/bank.npz")
    prog = programs(bank)
    out = root/"predictions"
    out.mkdir()
    np.savez(out/"programs.npz", **prog)
    gr = groups(bank, prog)
    scope = dict(repeat=len(gr), comparable=sum(len(i) > 1 for i in gr),
                 separable=sum(possible(i, prog) for i in gr))
    for part in PARTS:
        mask = bank["part"] == part
        s = {arm: int(sum(prog[arm][mask] != 0)) for arm in ARMS}
        s["changed_rule"] = int(sum(prog["moved"][mask] != prog["code"][mask]))
        s["requested"] = dict(Counter(prog["code"][mask].tolist()))
        s["active"] = dict(Counter(prog["code"][mask & (prog["P"] != 0)].tolist()))
        scope[part] = s
    print(scope)
    dump(out/"scope.json", scope)
    for model in MODELS:
        source = array(old/"data"/f"{model}_mirror.npz")
        ref = array(old/"predictions"/f"{model}_mirror_hash.npz")
        np.testing.assert_array_equal(source["h"], bank["h"])
        items = {}
        for k in ("R", "D", "F"):
            pred, calls, _ = policy(source, "hash", k, np.zeros(15))
            np.testing.assert_array_equal(pred, ref[k])
            np.testing.assert_array_equal(calls, ref[k+"_calls"])
            items[k], items[k+"_calls"] = pred, calls
        for arm in ARMS:
            items[arm] = answer(prog[arm], bank["h"], items["R"])
            items[arm+"_calls"] = items["R_calls"]
        np.savez(out/(model+".npz"), **items)
    dump(out/"seal.json", dict(version=version, files={f.name: digest(f) for f in out.iterdir()}))
    sealed(old, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
