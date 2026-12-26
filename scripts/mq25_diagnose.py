"""Post-hoc fold-local ranking and teacher substitutions on fixed MQ25 margins.

Usage: python -B scripts/mq25_diagnose.py MQ16 AUX FIT NEW.json.
No fitting, no supervised threshold optimization and no additional examples.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, checked, read, DATA
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_data import locked, MQ16, MODELS, REPORT
from mq25_fit import code
from mq25_score import hits


def rank(score, target, groups):
    """Positive-negative comparison within all specified groups, with half ties."""
    i, j = np.where((target[:, None] > 0) & (target[None, :] < 0))
    for grp in groups:
        match = grp[i] == grp[j]
        i, j = i[match], j[match]
    d = score[i]-score[j]
    outcome = (d > 1e-12).astype(float)+.5*(np.abs(d) <= 1e-12)
    return dict(pairs=len(i), positive=len(set(i)), negative=len(set(j)),
                rates=outcome.mean(0).tolist() if len(i) else None,
                ties=(np.abs(d) <= 1e-12).sum(0).tolist())


def diagnostic(pred, tag, y, folds, question):
    a, b = tag.T
    rankings = {}
    for j, key in enumerate(("action", "identity")):
        other = tag[:, 1-j]
        out = {}
        for name, extra in [("all", []), ("matched", [other]), ("text", [question]),
                            ("both", [question, other])]:
            arms = {k: rank(pred[k][:, :, j], tag[:, j], [folds, *extra])
                    for k in ("uv", "centered", "text", "roll")}
            require(arms["centered"] == arms["uv"], "centering changed within-fold ranks")
            del arms["centered"]
            out[name] = arms
        rankings[key] = out
    u, v = pred["uv"].transpose(2, 0, 1)
    arms = dict(uv=u*v, action=a[:, None]*v, identity=u*b[:, None],
                both=np.repeat((a*b)[:, None], 2, 1), direct=pred["direct"], product=pred["product"])
    groups = dict(all=np.ones(len(a), bool), rare=b > 0, usual=b < 0)
    tables = {}
    for name, mask in groups.items():
        tables[name] = dict(n=int(mask.sum()), **{
            k: int(hits(s[mask], y[mask]).sum()) for k, s in arms.items()})
    return dict(ranking=rankings, substitutions=tables,
                positive_identity_per_order=(v > 0).sum(0).tolist())


def run(source, aux, fit, out):
    meta = load(fit/"seal.json")
    require(meta["aux"] == digest(aux/"seal.json") and meta["code"] == code(), "fit mismatch")
    verify(fit, meta["files"])
    verify(source, MQ16)
    tags = locked(aux)
    plan = source/"plan"
    rows, idx = [checked(plan, n+".jsonl", "seal.json") for n in ("public", "index")]
    require(load(plan/"seal.json")["manifest"] == digest(DATA/"manifest.json"), "manifest drift")
    verify(DATA, {"train_gold.jsonl": load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]})
    target = {r["id"]: (1 if r["answer"] == "B" else -1) for r in read(DATA/"train_gold.jsonl")}
    hand = np.flatnonzero([r["part"] == "hand" for r in idx])
    results = {}
    for k in MODELS:
        with np.load(fit/k/"pred.npz", allow_pickle=False) as stored:
            require(np.array_equal(stored["index"], hand), "sample drift")
            loc = tags[k][hand, 1] != 0
            sub = hand[loc]
            pred = {n: stored[n][loc] for n in ("uv", "text", "centered", "roll", "direct", "product")}
        results[k] = diagnostic(pred, tags[k][sub], np.array([target[idx[i]["id"]] for i in sub]),
                                np.array([idx[i]["fold"] for i in sub]),
                                np.array([rows[i]["question"] for i in sub]))
        print(k, results[k]["substitutions"])
    dump(out, dict(models=results, code=digest(Path(__file__)), post_hoc=True,
                   protocol=digest(REPORT/"diagnostics.md")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "aux", "fit", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
