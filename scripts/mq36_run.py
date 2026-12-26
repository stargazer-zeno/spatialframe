"""Fit and evaluate MQ36 with archived training observations, from repo root.

mq36_run.py MQ16 MQ8 MQ28 MQ30_FIT MQ34_RUN MQ35_RUN NEW
Writes private parameters, held-out counterfactuals, predictions and a compact report.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq29_heads import CELLS
from mq30_data import plan, components, labels, prior
from mq34_joint import FIT, MODELS, frozen
from mq35_run import check, rebuild, PIN
from mq35_swap import heads
from mq36_heads import ARMS, SEED, SHUFFLES, combine, crossfit, features
from mq36_stats import evaluate, BASE

HERE = Path(__file__).resolve().parent
OLD = "3e935d7691ffebde6fd7feec53e19cc9dc20015fecf36d6fde58fe86e25111dd"


def verify_old(ref, old):
    check(ref)
    verify(old, {"seal.json": OLD})
    verify(old, load(old/"seal.json")["files"])
    meta = load(old/"decisions.json")
    verify(old, meta["files"])
    verify(HERE, meta["code"])
    require(meta["mq34"] == PIN and meta["mq30"] == FIT, "sources")


def action_rows(archive, key, idx, ids, expected):
    # rebuild() has already verified hashes, prompts, sample IDs and geometry order.
    table = {}
    for row in checked(archive/key, "logits.jsonl", "seal.json"):
        name = row["view"]
        if name in ("act0", "act1"):
            pos = row["id"], name
            require(pos not in table and row["id"] == row["image_id"], "duplicate or unbound")
            table[pos] = row["scores"]
    z = np.array([[table[idx[i]["id"], k] for k in ("act0", "act1")] for i in ids], dtype=float)
    raw = np.column_stack([features(z[:, j], j)[0] for j in (0, 1)])
    np.testing.assert_allclose(raw*[1, -1], expected, atol=1e-12, rtol=0)
    return z, raw


def build(key, archive, prev, fit, ref, old, public, idx, folds, groups):
    base = rebuild(key, archive, prev, fit, ref, public, idx, folds)
    with np.load(old/(key+".npz"), allow_pickle=False) as f:
        require(set(f) == set(base) and all(np.array_equal(f[k], v) for k, v in base.items()),
                "MQ35 drift")
    data, params = frozen(fit, key)
    ids, _, u, h = prior(prev, key, idx)
    ok = h != 0
    selected = ids[ok]
    f = folds[selected]
    z, raw = action_rows(archive, key, idx, selected, u[ok])
    estimated, weights = crossfit(z, f, groups[selected])
    s = data["H"][data["marked"]][ok]
    w = heads(params, "M", f)
    result = dict(index=ids, h=h, raw=raw, predicted=estimated,
                  **{k: base[k] for k in BASE})
    result.update({k: base["H"].copy() for k in ARMS})
    for cell, (i, j) in enumerate(CELLS):
        def decide(counter):
            return combine(s[:, i], raw[:, j], counter, h[ok], j, w[:, cell], w[:, cell ^ 1])
        generated = decide(estimated[:, j, :len(ARMS)])
        for col, arm in enumerate(ARMS):
            result[arm][ok, cell] = generated[:, col]
        # Only a reference check. Observed counter-view never enters an imputed arm.
        observed = decide(raw[:, 1-j, None])[:, 0]
        require(np.array_equal(observed, base["color"][ok, cell]), "teacher drift")
    return result, weights


def run(base, archive, prev, fit, ref, old, out):
    require(__debug__, "assertions required")
    verify_old(ref, old)
    public, idx, folds, parts = plan(base)
    groups = components(public, idx)
    out.mkdir()
    common, files = None, {}
    for key in MODELS:
        d, w = build(key, archive, prev, fit, ref, old, public, idx, folds, groups)
        ids, h = d["index"], d["h"]
        if common is None:
            common = ids, h
        require(np.array_equal(common[0], ids) and np.array_equal(common[1], h)
                and len(ids) == len(set(ids)) == 240 and (parts[ids] == "hand").all()
                and len(set(groups[ids])) == 199, "population")
        for name, values in ((key, d), (key+"_params", w)):
            p = out/(name+".npz")
            np.savez(p, **values)
            files[p.name] = digest(p)
    dump(out/"decisions.json", dict(files=files, mq35=OLD, mq34=PIN, mq30=FIT,
         mq28=digest(prev/"fit/seal.json"), mq16=digest(base/"plan/seal.json"),
         mq8={k: digest(archive/k/"seal.json") for k in MODELS},
         code={p.name: digest(p) for p in HERE.glob("mq36*.py")},
         protocol=digest(HERE.parent/"reports/mq36_pair/protocol.md"), seed=SEED, shuffles=SHUFFLES))
    verify(out, load(out/"decisions.json")["files"])
    ids = common[0]
    gold = labels(idx, ("hand",))[ids]
    models = {}
    for key in MODELS:
        with np.load(out/(key+".npz"), allow_pickle=False) as f:
            r = models[key] = evaluate(dict(f), gold, groups[ids])
        old_methods = load(old/"summary.json")["models"][key]["methods"]
        for method in BASE:
            require(all(r["methods"][method][name] == old_methods[method][name]
                        for name in ("mean", "all", "stable_wrong", "cells", "unanswered")), "reference")
        print(key, r["imputation"], r["methods"]["paired"])
    extra = all(v["imputation"]["extra_signal"] for v in models.values())
    upgrade = all(v["replace"] for v in models.values())
    dump(out/"summary.json", dict(models=models, extra_signal=extra, replace=upgrade,
                                  seed=SEED, draws=10000, shuffles=SHUFFLES))
    dump(out/"seal.json", {"files": {f: digest(out/f) for f in ("summary.json", "decisions.json")}})
    print("additional signal", extra, "replace M", upgrade)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "prev", "fit", "ref", "old", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
