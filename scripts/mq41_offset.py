"""Replay MQ41 from coefficients and decompose the calibration shift.

Usage: python -B scripts/mq41_offset.py MQ16 MQ28 MQ40_FIT MQ41_FIT NEW.json
No fit or QA label reader. Aggregates cover the paired subset only.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_data import MODELS
from mq25_fit import input_views
from mq25_score import sign
from mq30_data import prior
from mq41_fit import ARMS, METHODS, RUNS, code, population, split


def compare(actual, proxy):
    tp = int((actual & proxy).sum())
    total = int((actual | proxy).sum())
    return dict(shared=tp, missed=int(actual.sum())-tp, extra=int(proxy.sum())-tp,
                jaccard=tp/total if total else None)


def summarize(rows):
    a, b, c = np.concatenate(rows, axis=1)
    return dict(n=len(a), flips=int(a.sum()), affected=int(a.any(1).sum()),
                all_four=int(a.all(1).sum()), offset=compare(a, b), slope=compare(a, c))


def decompose(train, test, params):
    """Scores at the training centroid and slopes are exchanged independently."""
    center = train.mean(0)
    offset = params[:, -1]+params[:, :-1] @ center
    residual = (test-center) @ params[:, :-1].T
    full = residual+offset
    offsets = residual[:, 1:2]+offset
    slopes = residual+offset[1]
    def change(v):
        return sign(v[:, 0]) != sign(v[:, 2])
    return np.stack([change(v) for v in (full, offsets, slopes)])


def replay(x, folds, eligible, target, a, u, h, params, original):
    """Restore both levels directly, including the original inner-fold exclusions."""
    result = {k: [] for k in METHODS[1:]}
    n = len(h)
    covered = 0
    for outer in range(4):
        val = (folds == outer) & target
        tr = (folds != outer) & eligible & (h != 0)
        test = val & (h != 0)
        if not val.any():
            continue
        values = np.empty((len(ARMS), len(METHODS), val.sum(), 4))
        for base in "NCBLR":
            s = np.zeros((n, 2))
            for inner in range(4):
                mask = folds == inner
                tag = "".join(map(str, sorted({outer, inner})))
                w = params[base+"_omit"+tag]
                s[mask] = x[mask] @ w[:-1]+w[-1]
            for r, arm in enumerate(ARMS):
                if arm[0] == base:
                    values[r] = s[val].mean(1)[None, :, None]
            b = h[:, None]*u
            for cell in range(4):
                i, j = divmod(cell, 2)
                features = {"M": np.c_[s[:, i], b[:, j]], "fixed": np.c_[s[:, i], -u[:, j]],
                            "SA": np.c_[s[:, i], a[:, j]], "BBh": np.c_[b, h]}
                for key, z in features.items():
                    for r, arm in enumerate(ARMS):
                        if arm[0] == base:
                            coef = params[f"{arm}_fold{outer}_{key}"][cell]
                            values[r, METHODS.index(key), h[val] != 0, cell] = (
                                z[test] @ coef[:-1]+coef[-1])
                    if base == "B":
                        weights = np.stack([params[f"B{side}_fold{outer}_{key}"][cell]
                                            for side in "LBR"])
                        result[key].append(decompose(z[tr], z[test], weights))
        np.testing.assert_allclose(values, original[:, :, val[target]], atol=1e-9, rtol=0)
        require(np.array_equal(sign(values), sign(original[:, :, val[target]])), "decision")
        covered += values.size
    require(covered == original.size, "incomplete replay")
    return {key: np.concatenate([np.stack(v[j:j+4], axis=-1) for j in range(0, len(v), 4)], axis=1)
            for key, v in result.items()}


def run(source, previous, ref, fit, out):
    seal = load(fit/"seal.json")
    require(seal["code"] == code(), "code mismatch")
    verify(fit, seal["files"])
    public, idx, spec = population(source, previous, ref)
    index = spec["index"]
    results = {}
    for key, model in MODELS.items():
        data = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        ids, a, u, h = prior(previous, key, idx)
        require(np.array_equal(spec["hand"][index], ids) and np.array_equal(h, spec["h"]), "images")
        x = input_views(data, public)[0][ids]
        collect = {}
        with np.load(fit/(key+".npz"), allow_pickle=False) as margins:
            for name in RUNS:
                allowed, target = split(spec, name)
                with np.load(fit/(key+"_"+name+".npz"), allow_pickle=False) as f:
                    parts = replay(x, spec["folds"][index], allowed[index], target,
                                   a, u, h, dict(f), margins[name])
                group = collect.setdefault(name.rstrip("01"), {k: [] for k in parts})
                for k, v in parts.items():
                    group[k].append(v)
                print(key, name, margins[name].size, "margins matched", flush=True)
        results[key] = {axis: {k: summarize(v) for k, v in group.items()}
                        for axis, group in collect.items()}
        require(all(s["n"] == 184 for group in results[key].values() for s in group.values()),
                "coverage")
    dump(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "ref", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
