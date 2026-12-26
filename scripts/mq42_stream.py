"""Post hoc single-question review threshold replay on sealed MQ42 features.

Usage: python -B scripts/mq42_stream.py MQ16 MQ28 MQ40_FIT MQ41_FIT RUN NEW
Contains no new fitting or visual inference. Individual cuts remain private.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_fit import input_views
from mq25_score import sign
from mq30_data import labels, prior
from mq34_stats import effect
from mq41_score import bootstrap
from mq42_policy import review
from mq42_run import AXES, MODELS, PIN, RUNS, code, population, split


def request(margin, cutoff, has_pair):
    """Decide from the current score alone, with no access to another example."""
    require(np.isfinite(margin) and np.isfinite(cutoff) and cutoff >= 0, "nonfinite")
    return bool(has_pair and abs(margin) <= cutoff)


def thresholds(x, f, usable, b, params):
    """Recreate inner predictions on exactly the rows used to calibrate M."""
    cut = []
    for k in range(4):
        use = usable & (f != k)
        require(use.sum() >= 2, "calibration size")
        s = np.zeros((len(x), 2))
        for j in range(4):
            if j == k:
                continue
            key = "N_omit"+str(min(k, j))+str(max(k, j))
            w = params[key]
            rows = use & (f == j)
            s[rows] = x[rows] @ w[:-1]+w[-1]
        coef = params[f"NN_fold{k}_M"]
        v = (s[use][:, [0, 0, 1, 1]]*coef[:, 0]
             + b[use][:, [0, 1, 0, 1]]*coef[:, 1]+coef[:, 2])
        cut.append(np.quantile(abs(v), .25, axis=0, method="linear"))
    return np.stack(cut)


def prepare(source, previous, ref, folder, spec, public, idx, key):
    data = check_archive(source/MODELS[key], MODELS[key], load(source/"plan/seal.json")["files"]["public.jsonl"])
    ids, _, u, h = prior(previous, key, idx)
    require(np.array_equal(ids, spec["hand"][spec["index"]]) and np.array_equal(h, spec["h"]), "index")
    x = input_views(data, public)[0][ids]
    f, b = spec["folds"][spec["index"]], h[:, None]*u
    cuts = {axis: np.full((len(ids), 4), np.nan) for axis in AXES}
    for name in RUNS:
        allowed, target = split(spec, name)
        usable = allowed[spec["index"]] & (h != 0)
        with np.load(ref/(key+"_"+name+".npz"), allow_pickle=False) as params:
            table = thresholds(x, f, usable, b, dict(params))
        cuts[name.rstrip("01")][target] = table[f[target]]
    selected = {}
    for axis in AXES:
        with np.load(folder/(key+"_"+axis+".npz"), allow_pickle=False) as d:
            m = d["m"]
        selected[axis] = np.array([[request(m[i, j], cuts[axis][i, j], h[i] != 0)
                                    for j in range(4)] for i in range(len(h))])
    return {**selected, **{"cut_"+k: v for k, v in cuts.items()}}


def compare(pred, sel, y, groups):
    hits = {k: v == y[:, None] for k, v in pred.items()}
    draws = bootstrap(groups)
    results = {}
    for k, mask in sel.items():
        v = hits[k]
        info = dict(extra=float(mask.sum()/4), by_cell=mask.sum(0).tolist(),
                    mean=float(v.sum()/4), all=int(v.all(1).sum()),
                    gains=float((v & ~hits["M"]).sum()/4), losses=float((~v & hits["M"]).sum()/4))
        for other in ("M", "all_color"):
            z = hits[other]
            diff = pred[k] != pred[other]
            info["vs_"+other] = dict(versions=int(diff.sum()), images=int(diff.any(1).sum()),
                                    wins=int((v & ~z).sum()), losses=int((~v & z).sum()),
                                    mean=effect(*draws, v.mean(1), z.mean(1)),
                                    all=effect(*draws, v.all(1), z.all(1)))
        results[k] = info
    return results


def run(source, previous, parent, ref, folder, out):
    verify(ref, {"seal.json": PIN})
    verify(ref, load(ref/"seal.json")["files"])
    for path in ("seal.json", "selection.json"):
        seal = load(folder/path)
        require(seal["code"] == code(), "source")
        verify(folder, seal["files"])
    public, idx, spec = population(source, previous, parent)
    out.mkdir()
    for key in MODELS:
        np.savez(out/(key+".npz"), **prepare(source, previous, ref, folder, spec, public, idx, key))
    files = {p.name: digest(p) for p in out.glob("*.npz")}
    dump(out/"selection.json", dict(files=files, parent=digest(folder/"seal.json"),
                                   script=digest(Path(__file__)), quantile=.25,
                                   design=digest(Path("reports/mq42_conflict/supplement.md"))))
    verify(out, files)
    jobs = {}
    for key in MODELS:
        with np.load(out/(key+".npz"), allow_pickle=False) as chosen:
            for axis in AXES:
                with np.load(folder/(key+"_"+axis+".npz"), allow_pickle=False) as d, (
                        np.load(folder/(key+"_"+axis+"_answers.npz"), allow_pickle=False)) as before:
                    pred = {k: before[k] for k in ("M", "margin", "all_color")}
                    sel = dict(margin=d["margin"], stream=chosen[axis])
                    pred["stream"] = review(d["m"], sel["stream"], 1)
                    for k, mask in sel.items():
                        require(np.array_equal(pred[k], np.where(mask, pred["all_color"], pred["M"])),
                                "review replay")
                    jobs[key, axis] = pred, sel
    index = spec["index"]
    y = labels(idx, ("hand",))[spec["hand"][index]]
    results = {key: {a: compare(*jobs[key, a], y, spec["groups"][index]) for a in AXES}
               for key in MODELS}
    dump(out/"summary.json", results)
    dump(out/"seal.json", {p.name: digest(p) for p in out.iterdir()})
    for key, r in results.items():
        for a, v in r.items():
            print(key, a, "batch differing versions", v["margin"]["vs_all_color"]["versions"],
                  "stream extra/mean", v["stream"]["extra"], v["stream"]["mean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "parent", "ref", "folder", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
