"""Score sealed MQ26 order probes and audit the MQ25 training QA association.

Usage: python -B scripts/mq26_score.py MQ16 MQ25 FIT NEW.json.
Writes aggregates only. Teacher actions are not independent annotations.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import checked, dump, digest, DATA, read
from mq16_fit import load, require, DEPTHS
from mq23_transfer import verify
from mq25_data import MQ16, MODELS, locked, SEED
from mq25_score import hits
from mq26_fit import MQ25, TARGETS, VIEWS, provenance
from mq26_metrics import coverage, cells, layer, bootstrap, gate, ranking


def sealed(folder):
    meta = load(folder/"seal.json")
    require(meta["sources"] == provenance() and meta["views"] == list(VIEWS)
            and meta["targets"] == list(TARGETS)
            and set(meta["files"]) == {"order.npz", "q4.npz", "q8.npz"}, "run identity")
    verify(folder, meta["files"])
    with np.load(folder/"order.npz", allow_pickle=False) as f:
        data = dict(f)
    return meta, data


def qa(data, pred, action, gold):
    s, w, h, d = data["y"].T
    common = data["common"]
    groups = dict(all=h != 0, rare=h > 0, removed=~common, common=common,
                  conflict=common & (d > 0), agree=common & (d < 0),
                  wide_conflict=d > 0, wide_agree=d < 0)
    groups.update({k: common & u for k, u in cells(data["y"]).items()})
    original = {k: hits(pred[k], gold) for k in ("direct", "product")}
    single = dict(fixed=-action, shoulder=s*action, wrist=w*action, hand=h*action)
    result = {}
    for key, u in groups.items():
        result[key] = dict(n=int(u.sum()), **{k: int(v[u].sum()) for k, v in original.items()},
                           **{k: dict(available=int((v[u] != 0).sum()),
                                      correct=int((v[u] == gold[u]).sum())) for k, v in single.items()})
    return result


def run(source, previous, fit, out):
    seal, data = sealed(fit)
    verify(source, MQ16)
    verify(previous, MQ25)
    verify(previous/"fit", load(previous/"fit/seal.json")["files"])
    tags = locked(previous/"aux")
    plan = source/"plan"
    idx = checked(plan, "index.jsonl", "seal.json")
    hand = np.flatnonzero([r["part"] == "hand" for r in idx])
    loc = np.flatnonzero(tags["q4"][hand, 1])
    require(np.array_equal(hand[loc], data["index"]), "row order")
    geo = coverage(data)
    common = data["common"]
    y, fold, prompt = [data[k][common] for k in ("y", "fold", "prompt")]
    models, old = {}, {}
    for k in MODELS:
        with np.load(fit/(k+".npz"), allow_pickle=False) as f:
            x, prior, anchor = f["scores"], f["prior"], f["anchor"]
        with np.load(previous/"fit"/k/"pred.npz", allow_pickle=False) as f:
            require(np.array_equal(f["index"], hand) and
                    np.allclose(anchor, f["uv"][loc, :, 1], atol=1e-10, rtol=0), "anchor")
            old[k] = {n: f[n][loc] for n in ("direct", "product")}
        entry = {depth: layer(x[i], prior, y, fold, prompt) for i, depth in enumerate(DEPTHS)}
        entry["paired"] = bootstrap(x[1], y, fold, prompt)
        entry["anchor"] = ranking(anchor, data["y"][:, 2], data["fold"])
        models[k] = entry
    decision = gate(geo, models)
    # Use only training answers, after verification and completion of probe diagnostics.
    require(load(plan/"seal.json")["manifest"] == digest(DATA/"manifest.json"), "manifest")
    verify(DATA, {"train_gold.jsonl": load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]})
    answers = {r["id"]: r["answer"] for r in read(DATA/"train_gold.jsonl")}
    gold = np.array([{"A": -1, "B": 1}[answers[idx[i]["id"]]] for i in data["index"]])
    for k in MODELS:
        models[k]["qa"] = qa(data, old[k], tags[k][data["index"], 0], gold)
    dump(out, dict(coverage=geo, models=models, gate=decision, views=VIEWS, targets=TARGETS,
                   models_used=seal["models"], seed=SEED, protocol=seal["sources"]["protocol"],
                   code={f.name: digest(f) for f in [Path(__file__), Path(__file__).with_name(
                       "mq26_metrics.py"), Path(__file__).with_name("mq26_fit.py"),
                       Path(__file__).with_name("mq25_score.py")]}))
    print("Saved", out, "selection", decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "fit", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
