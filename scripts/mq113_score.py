"""Paired comparisons on allowlisted MirrorQA lower-limb training rows only.

python -B scripts/mq113_score.py MQ16 BLIND PIN OUT
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import DATA, digest, dump
from mq30_data import decode, plan
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq101_audit import paired, SEED, REPS
import mq113_decode as decoder
from mq113_inputs import PLAN, ARMS


def truth(source, data):
    _, index, _, parts = plan(source)
    ids = data["ids"]
    require(len(ids) == len(set(ids)) == 369 and min(ids) >= 0, "cohort")
    np.testing.assert_array_equal(parts[ids], data["part"])
    require(set(parts[ids]) == {"foot", "leg"}, "parts")
    keys = [index[i]["id"] for i in ids]
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "train digest")
    with path.open("rb") as f:
        answers = decode(f, set(keys))
    return np.array([answers[k] for k in keys])


def slices(data):
    marked = data["h"] != 0
    yield "all", np.ones(len(marked), bool)
    for part in ("foot", "leg"):
        yield part, data["part"] == part
    yield "fallback", ~marked
    yield "marked", marked
    for k in ("long", "ambiguous", "multi", "clipped"):
        take = data["clipE"] | data["clipO"] if k == "clipped" else data[k]
        yield k, marked & take
        yield "not_"+k, marked & ~take


def table(data, y, key):
    p = {k: data[key+k] for k in "DL"+ARMS}
    summary = {}
    for name, take in slices(data):
        g = data["group"][take]
        summary[name] = dict(n=len(g), groups=len(set(g)),
                             correct={k: int(sum(v[take] == y[take])) for k, v in p.items()},
                             **{"E_vs_"+k: paired(p[k][take], p["E"][take], y[take],
                                                 g if name in ("all", "foot", "leg", "marked") else None)
                                for k in "FO"})
    return dict(rows=summary, fresh_changes=int(sum(p["L"] != p["F"])),
                missing={k: int(sum(v == 0)) for k, v in p.items()},
                consistent={k: int(data[key+k+"_agree"].sum()) for k in ARMS},
                F_vs_L=paired(p["L"], p["F"], y), E_vs_L=paired(p["L"], p["E"], y),
                E_vs_D=paired(p["D"], p["E"], y, data["group"]))


def run(source, frozen, pin, out):
    info = seal(frozen, pin)
    require(info["code"] == digest(Path(decoder.__file__)) and info["plan"] == digest(PLAN), "version")
    data = array(frozen/"predictions.npz")
    y = truth(source, data)
    result = dict(seed=SEED, replicates=REPS, **{key: table(data, y, key) for key in MODELS})
    dump(out, result)
    for key in MODELS:
        print(key, result[key]["rows"]["all"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "frozen", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    run(*vars(cli.parse_args()).values())
