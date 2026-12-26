"""Rebuild and seal MQ35 grids on the hand intersection, then score.

From repo root: mq35_run.py MQ16 MQ8 MQ28 MQ30_FIT MQ34_RUN NEW
Writes private scores and decisions plus an aggregate summary.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import components, labels, plan, prior
from mq34_joint import frozen, replay_hands, MODELS, FIT
from mq35_swap import grid, heads, policies
from mq35_measure import score, decision

PIN = "224509723b85e4e9260ed16b707afa07beb4d17a260defe09cd90c9751fb78c2"
HERE = Path(__file__).resolve().parent
REPORT = HERE.parent/"reports/mq35_swap"


def check(path):
    verify(path, {"seal.json": PIN})
    verify(path, load(path/"seal.json")["files"])
    meta = load(path/"decisions.json")
    verify(path, meta["files"])
    verify(HERE, meta["code"])
    require(meta["fit"] == FIT and meta["mode"] == "hands", "reference")


def rebuild(key, archive, previous, fit, ref, public, idx, folds):
    baseline = replay_hands(archive, previous, fit, public, idx, folds, key)
    with np.load(ref/("hand_"+key+".npz"), allow_pickle=False) as z:
        require(set(z) == set(baseline) and all(np.array_equal(z[k], v) for k, v in baseline.items()),
                "reference predictions")
    data, params = frozen(fit, key)
    ids, a, u, h = prior(previous, key, idx)
    require(np.array_equal(ids, baseline["index"]) and np.array_equal(h, baseline["h"]), "alignment")
    s = data["H"][data["marked"]]
    m = grid(s, h[:, None]*u, h, heads(params, "M", folds[ids]))
    sa = grid(s, a, h, heads(params, "SA", folds[ids]))
    return dict(index=ids, h=h, grid=m, **policies(m, sa, baseline))


def run(base, archive, previous, fit, ref, out):
    require(__debug__, "assertions required")
    check(ref)
    public, idx, folds, parts = plan(base)
    out.mkdir()
    common, sources, files = None, {}, {}
    for key in MODELS:
        data = rebuild(key, archive, previous, fit, ref, public, idx, folds)
        ids, h = data["index"], data["h"]
        if common is None:
            common = (ids, h)
        require(np.array_equal(ids, common[0]) and np.array_equal(h, common[1])
                and len(set(ids)) == len(ids) == 240 and (parts[ids] == "hand").all(), "cohort")
        sources[key] = digest(archive/key/"seal.json")
        p = out/(key+".npz")
        np.savez(p, **data)
        files[p.name] = digest(p)
    seal = dict(files=files, mq34=PIN, mq30=FIT, mq28=digest(previous/"fit/seal.json"),
                mq16=digest(base/"plan/seal.json"), mq8=sources, protocol=digest(REPORT/"protocol.md"),
                code={p.name: digest(p) for p in HERE.glob("mq35*.py")})
    dump(out/"decisions.json", seal)
    verify(out, load(out/"decisions.json")["files"])
    # The only training label read occurs after both models are sealed.
    ids = common[0]
    clusters = components(public, idx)[ids]
    require(len(np.unique(clusters)) == 199, "cluster drift")
    gold = labels(idx, ("hand",))[ids]
    models = {}
    for key in MODELS:
        with np.load(out/(key+".npz"), allow_pickle=False) as z:
            models[key] = score(dict(z), gold, clusters)
        old = load(ref/"summary.json")["results"]["hand_hand"]["scores"][key]["methods"]
        for method in ("H", "M", "SA", "BBh"):
            require(all(models[key]["methods"][method][name] == old[method][name]
                        for name in ("mean", "all", "cells", "unstable", "unanswered")), "score drift")
        for axis, field in (("option", "first_axis"), ("color", "second_axis")):
            require(models[key]["diagnostics"][axis]["changed_questions"] == old["M"][field],
                    "edge drift")
        print(key, models[key]["diagnostics"]["color"])
    result = dict(models=models, decision=decision(models), seed=20261226, draws=10000)
    dump(out/"summary.json", result)
    dump(out/"seal.json", {"files": {f: digest(out/f) for f in ("summary.json", "decisions.json")}})
    print(result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "previous", "fit", "ref", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
