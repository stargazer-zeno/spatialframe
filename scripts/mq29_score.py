"""Score the sealed MQ29 assignment outcomes and matched interventions.

Usage: python -B scripts/mq29_score.py MQ16 MQ28 FIT NEW.json.
Only training labels are used. Outputs contain no question or image IDs.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq16_score import Cluster, DRAWS
from mq23_transfer import verify as pins
from mq25_data import MODELS, SEED
from mq28_heads import answer
from mq29_heads import ARMS, evaluate
from mq29_fit import identity, archives, views, anchor
from mq29_stats import arm, paired, donor, groups

BASES = ("S", "B", "SS", "BB", "BBh", "SA")
OTHERS = (("interaction", "add"), ("interaction", "M"), ("centered", "pooled"),
          ("centered", "M"), ("centered", "SA"), ("pooled", "SA"), ("anchor", "S"))


def costs():
    mixed = (296, 184)
    low = (480, 0)
    high = (112, 368)
    one = (296, 0)
    special = dict(S=low, SS=low, B=high, BB=high, BBh=high,
                   s=one, sh=one, b=(112, 184), anchor=(480, 368))
    return {name: dict(low=l, high=h, total=l+h)
            for name in ARMS for l, h in [special.get(name, mixed)]}


def validate(d, params, folds, reference):
    ix, a, u, h, s, old = reference
    f = folds[ix]
    for k, v in dict(index=ix, A=a, U=u, order=h, fold=f).items():
        require(np.array_equal(d[k], v), "source "+k)
    anchor(d, s, old)
    require(set(d) == {"index", "order", "fold", "S_raw", "A", "U", *ARMS}
            and all(np.isfinite(v).all() for v in [*params.values(), *d.values()]), "nonfinite")
    unavailable = h == 0
    base = answer(s[unavailable])[:, None]
    for key in ARMS:
        require(d[key].shape == (len(h), 4) and np.isin(d[key], [-1, 0, 1]).all() and
                np.all(d[key][unavailable] == base), "invalid decisions")
    for k in range(4):
        prefix = f"fold{k}_"
        pars = {name[len(prefix):]: x for name, x in params.items() if name.startswith(prefix)}
        sel = (h != 0) & (f == k)
        reproduced = evaluate(d["S_raw"][sel], a[sel], u[sel], h[sel], pars)
        require(all(np.array_equal(d[key][sel], v) for key, v in reproduced.items()), "replay")


def positive(r):
    return bool(r["valid"] and r["ci_pp"][0] > 0)


def criteria(pairs, controls):
    good = all(positive(pairs["M_vs_"+k]) for k in BASES)
    consistent = all(min(pairs["M_vs_"+k]["net_by_cell"]) >= 0 for k in ("S", "SA"))
    mechanism = all(positive(r) for r in [pairs["M_vs_fixed"], pairs["interaction_vs_add"],
                                        controls["identity"], controls["action"]])
    correction = all(positive(pairs["centered_vs_"+k]) for k in ("pooled", "M"))
    return dict(budget=good and consistent, correspondence=mechanism,
                upgrade=good and consistent and mechanism, correction=correction)


def score(d, params, y, q):
    h, f = d["order"], d["fold"]
    boot = Cluster(q)
    weights = boot.w[:, boot.idx]
    arms = {key: arm(d[key], y, h, f) for key in ARMS}
    hit = {k: d[k] == y[:, None] for k in ARMS}
    contrasts = [("M", k) for k in ARMS if k != "M"]+list(OTHERS)
    pairs = {a+"_vs_"+b: paired(hit[a], hit[b], weights, h, f) for a, b in contrasts}
    controls = {k: donor(d, y, weights, params, k) for k in ("identity", "action", "B_identity")}
    return dict(arms=arms, pairs=pairs, controls=controls, criteria=criteria(pairs, controls),
                shifts=[params[f"fold{k}_shift"].tolist() for k in range(4)])


def run(source, previous, fit, out):
    require(__debug__, "assertions required")
    seal = load(fit/"seal.json")
    require(seal["sources"] == identity() and seal["models"] == MODELS
            and set(seal["files"]) == {m+s for m in MODELS for s in (".npz", "_params.npz")}, "fit")
    pins(fit, seal["files"])
    rows, idx, y, folds, _ = archives(source, previous)
    history = load(previous/"score.json")["models"]
    models, cohort = {}, None
    for key in MODELS:
        with np.load(fit/(key+".npz"), allow_pickle=False) as data:
            d = dict(data)
        with np.load(fit/(key+"_params.npz"), allow_pickle=False) as data:
            params = dict(data)
        validate(d, params, folds, views(previous, key, idx, rows))
        ix, h = d["index"], d["order"]
        flags = np.column_stack([ix, h])
        require(cohort is None or np.array_equal(cohort, flags), "mixed cohorts")
        cohort = flags
        q = np.array([rows[i]["question"] for i in ix])
        result = score(d, params, y[ix], q)
        old = history[key]
        for name, r in [("S", old["common"]["SB"]["arms"]["never"]),
                        ("B", old["common"]["SB"]["arms"]["always"]),
                        ("anchor", old["fusion"]["arms"]["SB_plain"])]:
            require(result["arms"][name]["correct"] == r["correct"], "historical counts")
        models[key] = result
        print(key, {k: v["correct"] for k, v in result["arms"].items()}, result["criteria"])
    support = {name: dict(n=int(mask.sum()), prompts=len(set(q[mask])),
                          folds=np.bincount(folds[ix][mask], minlength=4).tolist())
               for name, mask in dict(all=np.ones(len(ix), bool), **groups(h)).items()}
    checks = {k: all(r["criteria"][k] for r in models.values()) for k in result["criteria"]}
    dump(out, dict(models=models, support=support, inputs=costs(), backbones=MODELS, draws=DRAWS,
                   criteria=checks, seed=SEED, protocol=seal["sources"]["protocol"],
                   scripts={p: digest(Path(__file__).with_name(p+".py")) for p in
                            ("mq29_fit", "mq29_heads", "mq29_score", "mq29_stats", "mq16_score")}))
    print("MirrorQA train", len(ix), out.resolve(), checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "fit", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
