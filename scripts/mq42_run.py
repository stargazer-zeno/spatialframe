"""Label-free selection and private replay of targeted MirrorQA observations.

Usage: python -B scripts/mq42_run.py MQ16 MQ28 MQ40_FIT MQ41_FIT NEW
Selection masks are written and checked before consulting paired observations.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_data import MODELS
from mq25_fit import input_views
from mq25_score import sign
from mq30_data import prior
from mq41_fit import population, split, code as previous_code, RUNS, METHODS, ARMS
from mq42_policy import screen, review, RULES

PIN = "da4abfb451f4d85dc614c8d5eb039cfdf03240a500d9bf56e1aaddec68a46382"
AXES = ("standard", "hold", "role")
BUDGET = 46


def code():
    root = Path(__file__).parent
    return dict(parent=previous_code(), source=PIN, budget=BUDGET,
                design=digest(root.parent/"reports/mq42_conflict/protocol.md"),
                scripts={k: digest(root/("mq"+k+".py")) for k in
                         ("16_score", "41_score", "42_run", "42_policy", "42_score")})


def inputs(x, b, h, f, params, saved):
    """Compute pre-review S, B and the three M variants from matched inputs."""
    n = len(f)
    result = dict(h=h, b=b[:, [0, 1, 0, 1]])
    for base in ("N", "B"):
        s = np.empty((n, 2))
        for k in np.unique(f):
            w = params[f"{base}_omit{k}"]
            s[f == k] = x[f == k] @ w[:-1]+w[-1]
        if base == "N":
            result["s"] = s[:, [0, 0, 1, 1]]
        for arm, key in (("NN", "m"), ("BL", "lo"), ("BR", "hi")):
            if arm[0] != base:
                continue
            w = np.stack([params[f"{arm}_fold{k}_M"] for k in range(4)])[f]
            value = w[:, :, 0]*s[:, [0, 0, 1, 1]] + w[:, :, 1]*result["b"] + w[:, :, 2]
            value[h == 0] = s[h == 0].mean(1, keepdims=True)
            expected = saved[ARMS.index(arm), METHODS.index("M")]
            np.testing.assert_allclose(value, expected, atol=1e-9, rtol=0)
            require(np.array_equal(sign(value), sign(expected)), "decision drift")
            result[key] = expected
    return result


def gather(x, spec, b, ref, key):
    index, h = spec["index"], spec["h"]
    folds = spec["folds"][index]
    data = {axis: dict(group=np.full(len(h), -1, int)) for axis in AXES}
    with np.load(ref/(key+".npz"), allow_pickle=False) as saved:
        for name in RUNS:
            _, t = split(spec, name)
            out = data[name.rstrip("01")]
            require((out["group"][t] == -1).all(), "duplicate target")
            out["group"][t] = folds[t]+4*int(name.endswith("1"))
            with np.load(ref/(key+"_"+name+".npz"), allow_pickle=False) as p:
                part = inputs(x[t], b[t], h[t], folds[t], p, saved[name])
            for field, value in part.items():
                out.setdefault(field, np.zeros((len(h), *value.shape[1:]), value.dtype))[t] = value
    require(all((d["group"] >= 0).all() for d in data.values()), "missing rows")
    return data


def seal(folder, name, files):
    manifest = dict(code=code(), files={k: digest(folder/k) for k in files})
    dump(folder/name, manifest)
    verify(folder, load(folder/name)["files"])


def run(source, previous, parent, ref, out):
    initial = code()
    verify(ref, {"seal.json": PIN})
    meta = load(ref/"seal.json")
    require(meta["code"] == previous_code(), "archive")
    verify(ref, meta["files"])
    public, idx, spec = population(source, previous, parent)
    out.mkdir()
    names = []
    for key, model in MODELS.items():
        ids, _, u, h = prior(previous, key, idx)
        require(np.array_equal(spec["hand"][spec["index"]], ids)
                and np.array_equal(spec["h"], h), "order")
        old = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x = input_views(old, public)[0][ids]
        for axis, d in gather(x, spec, h[:, None]*u, ref, key).items():
            selected = screen(d, BUDGET)
            names.append(key+"_"+axis+".npz")
            np.savez(out/names[-1], **d, **selected)
            print(key, axis, "sealed candidates", d["m"].size, flush=True)
    require(code() == initial, "source changed")
    seal(out, "selection.json", names)
    files = ["selection.json"]
    for key in MODELS:
        with np.load(ref/(key+".npz"), allow_pickle=False) as saved:
            for axis in AXES:
                with np.load(out/(key+"_"+axis+".npz"), allow_pickle=False) as file:
                    d = dict(file)
                masks = screen(d, BUDGET)
                require(all(np.array_equal(d[k], masks[k]) for k in RULES), "selection")
                eligible = np.broadcast_to(d["h"][:, None] != 0, d["m"].shape)
                pred = dict(M=sign(d["m"]), all_color=review(d["m"], eligible, 1))
                pred["BBh"] = np.zeros_like(pred["M"])
                for name in RUNS:
                    if name.rstrip("01") == axis:
                        _, t = split(spec, name)
                        pred["BBh"][t] = sign(saved[name][ARMS.index("NN"), METHODS.index("BBh")])
                for k in RULES:
                    pred[k] = review(d["m"], d[k], 1)
                    pred[k+"_option"] = review(d["m"], d[k], 2)
                require(all(np.array_equal(v[~eligible], pred["M"][~eligible]) for v in pred.values()),
                        "fallback")
                files.append(key+"_"+axis+"_answers.npz")
                np.savez(out/files[-1], **pred)
    require(code() == initial, "source changed")
    seal(out, "seal.json", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "previous", "parent", "ref", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
