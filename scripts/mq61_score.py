"""Score sealed HICO and MirrorQA training predictions; never refit on target.

python -B scripts/mq61_score.py BASE INPUT FIT NEW
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, DATA
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import components, decode, plan
from mq61_data import PROTOCOL, KEYS
from mq61_fit import METHODS
import mq61_fit

SEED = 20261226


def array(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def read(base, folder, fit):
    bank, seal = (load(p/"seal.json") for p in (folder, fit))
    require(seal["inputs"] == digest(folder/"seal.json") and bank["protocol"] == digest(PROTOCOL)
            and seal["code"] == digest(Path(mq61_fit.__file__)), "binding")
    verify(folder, bank["files"])
    verify(fit, seal["files"])
    verify(fit, load(fit/"models.json"))
    train, test, hist = [array(folder/(p+".npz")) for p in ("train", "target", "history")]
    public, idx, _, parts = plan(base)
    ids = test["ids"]
    require(len(np.unique(ids)) == 240 and (parts[ids] == "hand").all() and
            np.array_equal(components(public, idx)[ids], test["cluster"]), "target cohort")
    for k in KEYS:
        pred = array(fit/(k+"_target.npz"))
        require(set(pred) == set(METHODS) | {"D"} and all(
                v.shape == (240,) and np.isin(v, [-1, 0, 1]).all() for v in pred.values()), "sealed outputs")
    path = DATA/"train_gold.jsonl"
    verify(DATA, {path.name: load(DATA/"manifest.json")["outputs"][path.name]})
    selected = [idx[i]["id"] for i in ids]
    with path.open("rb") as stream:
        gold = decode(stream, set(selected))
    y = np.array([gold[k] for k in selected])
    return train, test, hist, y


def stats(pred, y, mask):
    n = int(mask.sum())
    def one(v):
        return dict(correct=int(sum(mask & (v == y))), unanswered=int(sum(mask & (v == 0))))
    return dict(n=n, **{k: one(a) for k, a in pred.items()})


def effects(pred, y, groups, mask):
    cats, idx = np.unique(groups[mask], return_inverse=True)
    n = len(cats)
    require(n > 0, "empty comparison")
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    den = np.bincount(idx)[draws].sum(1)
    out = {}
    g = (pred["G"][mask] == y[mask]).astype(int)
    for k, v in pred.items():
        if k == "G":
            continue
        delta = g-(v[mask] == y[mask])
        vals = np.bincount(idx, weights=delta)[draws].sum(1)/den
        out[k] = dict(pp=float(100*delta.mean()), ci=np.percentile(100*vals, [2.5, 97.5]).tolist(),
                      gained=int(sum(delta > 0)), hurt=int(sum(delta < 0)),
                      changed=int(sum(pred["G"][mask] != v[mask])), groups=n)
    return out


def report(pred, y, groups, masks):
    masks = dict(masks, all=np.ones(len(y), bool), left=y == -1, right=y == 1)
    return dict(counts={k: stats(pred, y, mask) for k, mask in masks.items()},
                effects={k: effects(pred, y, groups, masks[k]) for k in ("all", "pair") if k in masks})


def evaluate(key, fit, train, test, hist, y):
    old = array(fit/(key+"_source.npz"))
    src = report(old, train["y"], train["noun"], dict(reverse=train["ref"] == -1,
                 aligned=train["ref"] == 1, first=train["block"] == 0, second=train["block"] == 1))
    target = array(fit/(key+"_target.npz"))
    for k in ("H", "BBh"):
        z = hist[key+"_"+k]
        require((z == z[:, :1]).all(), "historical variants")
        target[k] = z[:, 0]
    s, h = test["state"], test["h"]
    both = s == 3
    masks = dict(pair=both, single=abs(s) == 1, other=(s == 2) | (s == 0),
                 aligned=h == 1, reverse=h == -1)
    dst = report(target, y, test["cluster"], masks)
    m = hist[key+"_M"] == y[:, None]
    dst["M"] = {k: dict(mean=float(m[mask].sum(0).mean()), all=int(m[mask].all(1).sum()))
                for k, mask in dict(masks, all=np.ones(len(y), bool)).items()}
    dst["inputs"] = {k: 2*int(sum(abs(s) != 1)) for k in METHODS}
    dst["inputs"].update(D=2*len(y), P=2*int(sum(masks["other"] | (both & (abs(test["conf"]) <= 1e-12)))),
                         H=2*len(y), M=2*len(y), BBh=2*len(y))
    return dict(source=src, target=dst, fit=load(fit/(key+"_fit.json"))["full"])


def gate(result):
    t = result["target"]
    cnt = t["counts"]["all"]
    return all(t["effects"]["all"][k]["ci"][0] > 0 for k in METHODS if k != "G") and (
        cnt["G"]["correct"] > max(cnt["BBh"]["correct"], t["M"]["all"]["mean"]))


def run(base, folder, fit, out):
    args = read(base, folder, fit)
    models = {k: evaluate(k, fit, *args) for k in KEYS}
    checks = {k: gate(v) for k, v in models.items()}
    result = dict(models=models, audit=load(folder/"audit.json"), checks=checks, advance=all(checks.values()))
    out.mkdir()
    dump(out/"results.json", result)
    dump(out/"seal.json", dict(predictions=digest(fit/"seal.json"), code=digest(Path(__file__)),
                               results=digest(out/"results.json")))
    print(out/"results.json", checks)
    for k, v in models.items():
        for part in ("source", "target"):
            c = v[part]["counts"]["all"]
            print(k, part, c["n"], {p: a["correct"] for p, a in c.items() if p != "n"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "folder", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
