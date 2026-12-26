"""Cross frozen MQ48 inputs and heads without training labels.

python -B scripts/mq49_cross.py BASE ARCHIVE FIT LOWER_RESPONSE LOWER_CAPTURE
    MQ31 MQ32 HAND_RESPONSE HAND_CAPTURE MQ37 NEW_DIR
Inputs are MQ48 full run directories, not smoke runs. Keep the output private.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require
from mq25_score import sign
from mq30_data import plan
from mq34_joint import frozen, MODELS
from mq35_swap import grid, heads, policies, pool
from mq46_switch import inputs, prepare, SCENES

PINS = {"lower": "64cd8bd150fef15ac1e3c08c1e917d894e4587cd923b4c4b50d0748ce26a434e",
        "hand": "f30c63e97cc51e5cfdef0811ac28645549ff631ef47aff8b1803ced22701da69"}


def source():
    root = Path(__file__).resolve().parent
    names = ["mq49_cross", "mq49_score", "mq35_swap", "mq35_measure", "mq46_switch", "mq46_pairs"]
    return {k: digest(root/(k+".py")) for k in names} | {
        "design": digest(root.parent/"reports/mq49_color/protocol.md")}


def project(m):
    """Average inputs at each fixed readout. Check linearity independently in cross()."""
    require(m.ndim == 3 and m.shape[1:] == (4, 4) and np.isfinite(m).all(), "invalid grid")
    j = np.arange(4)
    return sign((m[:, j, j]+m[:, j, j ^ 1])/2).astype(np.int8)


def cross(factors, high, sa_weights, baseline):
    s, u, h, w = (factors[k] for k in ("s", "u", "h", "w"))
    require(not u[h == 0].any(), "unmarked action")
    m = grid(s, h[:, None]*u, h, w)
    sa = grid(s, high, h, sa_weights)
    pred = policies(m, sa, baseline)
    pred["P"] = project(m)
    direct = (s[:, [0, 0, 1, 1]]*w[:, :, 0] +
              (h*u.mean(1))[:, None]*w[:, :, 1]+w[:, :, 2])
    direct[h == 0] = s[h == 0].mean(1, keepdims=True)
    require(np.array_equal(sign(direct), pred["P"]), "fixed readout mismatch")
    require(np.array_equal(sign(pool(np.diagonal(m, axis1=1, axis2=2), 1)), pred["color"]),
            "matched readout mismatch")
    for name, v in pred.items():
        require(np.array_equal(v[h == 0], baseline["H"][h == 0]), "fallback "+name)
    return dict(grid=m, u=u, h=h, **pred)


def build(base, archive, fit, lower_response, lower_capture, first, second, hand_response,
          hand_capture, prior, out):
    public, idx, folds, parts = plan(base)
    out.mkdir()
    before = source()
    for kind, response, capture in [("lower", lower_response, lower_capture),
                                    ("hand", hand_response, hand_capture)]:
        folder = response/"blind"
        require(digest(folder/"seal.json") == PINS[kind], "wrong MQ48 run")
        target = [capture, response/"q4", response/"q8"]
        actual, raw = inputs(folder, base, archive, public, idx, target,
                             [first, second] if kind == "lower" else None,
                             prior if kind == "hand" else None)
        require(actual == kind, "wrong kind")
        scenarios = prepare(fit, folder, archive, public, idx, folds, parts, kind, raw)
        for name in SCENES[kind]:
            for key in MODELS:
                ids, baseline, factors = scenarios[name][key]
                _, params = frozen(fit, key)
                high = raw[1][key][name][0]
                result = cross(factors, high, heads(params, "SA", folds[ids]), baseline)
                np.savez(out/(name+"_"+key+".npz"), index=ids, **result)
                print(kind, name, key, len(ids), "rows verified")
    require(before == source(), "source drift")
    dump(out/"seal.json", dict(inputs=PINS, code=before, subject_verified=False,
                               files={p.name: digest(p) for p in out.glob("*.npz")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "archive", "fit", "lower_response", "lower_capture", "first", "second",
                "hand_response", "hand_capture", "prior", "out"):
        parser.add_argument(key, type=Path)
    build(**vars(parser.parse_args()))
