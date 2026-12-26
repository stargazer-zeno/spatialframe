"""Score both sealed MQ62 settings, including common fallbacks and historical controls.

python -B scripts/mq62_score.py BASE MQ61 ROOT
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan
from mq46_pairs import pairs
from mq61_audit import linked
from mq61_data import KEYS
from mq61_score import array, read, effects, stats
from mq62_extract import direct
from mq62_fit import METHODS
from mq62_views import SOURCE, PROTOCOL
import mq62_predict

PREVIOUS = "a59d2830abc17a9a393dc827fab1cdc051c4734598eabe1bdd9e11ebcba6b47f"
ARMS = (*METHODS, "B", "D")


def check(root, prior):
    verify(prior, {"input/seal.json": SOURCE, "fit/seal.json": PREVIOUS})
    fit, saved = root/"fit", root/"predictions"
    info = load(saved/"seal.json")
    require(info["code"] == digest(Path(mq62_predict.__file__)) and
            info["fit"] == digest(fit/"seal.json") and
            load(fit/"seal.json")["protocol"] == digest(PROTOCOL), "binding")
    verify(saved, info["files"])
    verify(fit, load(fit/"seal.json")["files"])
    for key in KEYS:
        for name in ("high", "low"):
            p = array(saved/(key+"_"+name+".npz"))
            require(set(p) == set(ARMS) and all(v.shape == (240,) and np.isin(v, [-1, 0, 1]).all()
                    for v in p.values()), "prediction coverage")


def summary(pred, y, groups, subsets):
    require("G" not in pred and "K" in pred, "comparison name")
    # Reuse MQ61 paired resampling, with the present K in the reference slot.
    comp = dict(pred)
    comp["G"] = comp.pop("K")
    masks = dict(subsets, all=np.ones(len(y), bool), left=y == -1, right=y == 1)
    return dict(counts={n: stats(pred, y, mask) for n, mask in masks.items()},
                gaps={n: effects(comp, y, groups, masks[n]) for n in ("all", "pair") if n in masks})


def source(root, key, train):
    p = array(root/"fit"/(key+"_held.npz"))
    p["D"] = direct(array(root/"states"/(key+"_source.npz"))["logits"])
    ref = train["ref"]
    out = summary(p, train["y"], train["noun"], dict(aligned=ref == 1, reverse=ref == -1,
                  first=train["block"] == 0, second=train["block"] == 1))
    out["action"] = {k: int(sum(v*train["h"] == train["y"]*ref)) for k, v in p.items() if k not in ("D", "Y")}
    out["full"] = load(root/"fit"/(key+"_fit.json"))[-1]["diagnostics"]
    return out


def evaluate(root, prior, key, setting, test, hist, y, links):
    p = array(root/"predictions"/(key+"_"+setting+".npz"))
    h, state = test["h"], test["state"]
    pair = state == 3
    p["F"] = array(prior/"fit"/(key+"_target.npz"))["F"]
    p["Fstar"] = np.where(pair, p["F"], p["B"])
    for k in ("H", "BBh"):
        values = hist[key+"_"+k]
        require((values == values[:, :1]).all(), "historical variants")
        p[k] = values[:, 0]
    masks = dict(single=abs(state) == 1, other=(state == 0) | (state == 2), pair=pair,
                 aligned=h == 1, reverse=h == -1)
    out = summary(p, y, test["cluster"], masks)
    m = hist[key+"_M"] == y[:, None]
    out["M"] = {k: dict(mean=float(m[mask].sum(0).mean()), all=int(m[mask].all(1).sum()))
                for k, mask in dict(masks, all=np.ones(len(y), bool)).items()}
    out["same_text"] = linked(p, y, links)
    out["inputs"] = {k: 2*int(sum(abs(state) != 1)) for k in p}
    out["inputs"].update({k: 2*len(y) for k in ("D", "H", "BBh", "M")})
    return out


def gate(v):
    counts = v["counts"]["all"]
    return (all(v["gaps"]["all"][k]["ci"][0] > 0 for k in ("A", "Y", "J", "S", "Q", "N", "B"))
            and counts["K"]["correct"] >= max(counts["Fstar"]["correct"], counts["BBh"]["correct"],
                                               v["M"]["all"]["mean"]))


def run(base, prior, root):
    check(root, prior)
    train, test, hist, y = read(base, prior/"input", prior/"fit")
    public, idx = plan(base)[:2]
    links = pairs(*[[s[i] for i in test["ids"]] for s in (public, idx)], y)
    require(len(links["change"]) == 14 and len(links["keep"]) == 54, "links")
    models = {}
    for k in KEYS:
        result = dict(source=source(root, k, train))
        for mode in ("high", "low"):
            result[mode] = evaluate(root, prior, k, mode, test, hist, y, links)
        models[k] = result
        for mode in ("source", "high", "low"):
            print(k, mode, {m: v["correct"] for m, v in result[mode]["counts"]["all"].items() if m != "n"})
    out = root/"score"
    out.mkdir()
    passed = {k: gate(v["high"]) for k, v in models.items()}
    dump(out/"results.json", dict(models=models, checks=passed, advance=all(passed.values()),
        archives=load(root/"states/audit.json"), audit=load(root/"predictions/audit.json")))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), results=digest(out/"results.json"),
        predictions=digest(root/"predictions/seal.json")))
    print(out/"results.json", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
