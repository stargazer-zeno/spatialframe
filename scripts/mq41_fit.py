"""Seal MQ41 coefficients and margins for two archived MirrorQA feature sets.

Usage: python -B scripts/mq41_fit.py MQ16 MQ28 MQ40_FIT NEW
Run mq41_score.py on the sealed output. No image or model inference.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_data import MODELS
from mq25_fit import input_views
from mq25_score import sign
from mq30_data import labels, plan, prior
from mq34_joint import METHODS
from mq40_fit import design, code as previous_code
from mq41_heads import ARMS, experiment

PIN = "1dc684b7e66e362176d9f2d8a321882dcdc568768e2c7843caae3a19f0d6ac0e"
RUNS = ("standard", "hold0", "hold1", "role0", "role1")


def code():
    root = Path(__file__).parent
    return dict(parent=previous_code(), prior=PIN, models=MODELS, arms=list(ARMS),
                methods=list(METHODS), protocol=digest(root.parent/"reports/mq41_priors/protocol.md"),
                scripts={k: digest(root/("mq41_"+k+".py")) for k in ("heads", "fit", "score")})


def population(source, previous, ref):
    verify(ref, {"seal.json": PIN})
    seal = load(ref/"seal.json")
    require(seal["code"] == previous_code() and seal["methods"] == list(METHODS), "prior version")
    verify(ref, {f: seal["files"][f] for f in ("masks.npz", "q4.npz", "q8.npz")})
    public, idx, folds, parts = plan(source)
    spec = design(public, idx, folds, parts, previous)
    with np.load(ref/"masks.npz", allow_pickle=False) as old:
        require(all(np.array_equal(old[k], v) for k, v in spec.items()), "split mismatch")
    return public, idx, spec


def split(spec, name):
    require(name in RUNS, "unknown study")
    if name == "standard":
        return (np.ones(len(spec["hand"]), bool), np.ones(len(spec["index"]), bool))
    allowed = spec[name][0]
    target = spec[name[:-1]] == int(name[-1])
    require(not np.isin(spec["groups"][allowed], spec["groups"][target]).any(), "group overlap")
    return allowed, target[spec["index"]]


def validate(margin, ref, h):
    require(margin.shape == (len(ARMS), len(METHODS), len(h), 4)
            and np.isfinite(margin).all(), "margins")
    require(np.array_equal(sign(margin[ARMS.index("NN")]), ref), "reference")
    require(np.array_equal(margin[:, :, h == 0], np.broadcast_to(
        margin[:, :1, h == 0], margin[:, :, h == 0].shape)), "fallback")
    for j, p in enumerate(ARMS):
        for i, q in enumerate(ARMS[:j]):
            if p[0] == q[0]:
                require(np.array_equal(margin[i, 0], margin[j, 0]), "H drift")
            if p[1] == q[1]:
                k = METHODS.index("BBh")
                require(np.array_equal(margin[i, k, h != 0], margin[j, k, h != 0]), "BBh drift")


def run(source, previous, ref, out):
    require(__debug__, "assertions required")
    start = code()
    public, idx, spec = population(source, previous, ref)
    hand, index, f = (spec[k] for k in ("hand", "index", "folds"))
    out.mkdir()
    y = labels(idx, ("hand",))[hand]
    for key, model in MODELS.items():
        data = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x = input_views(data, public)[0][hand]
        ids, a, u, h = prior(previous, key, idx)
        require(np.array_equal(ids, hand[index]) and np.array_equal(h, spec["h"]), "alignment")
        saved = {}
        with np.load(ref/(key+".npz"), allow_pickle=False) as old:
            for name in RUNS:
                allowed, target = split(spec, name)
                margin, pars = experiment(x, y, f, allowed, (index, a, u, h))
                values = margin[:, :, target]
                before = old["reference"] if name == "standard" else old[name+"_XX"][0]
                validate(values, before, h[target])
                np.savez(out/(key+"_"+name+".npz"), **pars)
                saved[name] = values
                print(key, name, "MQ40 match", before.size, "all margins", values.size, flush=True)
        np.savez(out/(key+".npz"), **saved)
    require(start == code(), "code changed")
    dump(out/"seal.json", dict(code=start, files={p.name: digest(p) for p in out.glob("*.npz")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "ref", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
