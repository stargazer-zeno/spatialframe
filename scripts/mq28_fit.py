"""Reconstruct and freeze MQ28 out-of-fold decisions on MirrorQA training rows.

Usage: python -B scripts/mq28_fit.py MQ8 MQ16 MQ25 MQ27 NEW.
All input archives are read-only. The outputs are private, with no answer key.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq8_read import read_scores
from mq16_fit import require, verify, load
from mq23_transfer import verify as pins
from mq25_data import MODELS, MQ16
from mq25_fit import verify_split, input_views, FOLDS, code as previous_code
from mq25_heads import affine, apply
from mq26_fit import MQ25
from mq27_views import plan, margins, provenance
from mq28_heads import DIRECTIONS, PAIRS, train_switch, choose, train_fusion, fuse, quotas, answer

REPORT = Path("reports/mq28_reliability")
MQ27 = {"views/seal.json": "0e5b9c03352ef974598fddbe5117cd1d69d769a01db13916560c8581b15d8fed"}
BUDGET = 46


def identity():
    p = Path(__file__)
    return dict(views=provenance(), mq27=MQ27, mq25=MQ25, earlier=previous_code(),
                protocol=digest(REPORT/"protocol.md"), fit=digest(p),
                heads=digest(p.with_name("mq28_heads.py")))


def alignment(jobs, common, index):
    lookup = {r["id"]: j for j, r in enumerate(jobs)}
    require(len(lookup) == len(jobs), "duplicate jobs")
    dest = np.array([lookup.get(row["id"], -1) if row["part"] == "hand" else -1 for row in index])
    require(np.array_equal(np.sort(dest[dest >= 0]), np.flatnonzero(common)), "wrong intersection")
    return dest


def fixed(archive, old, key, jobs, dest):
    rows, used, _, _, colors = read_scores(archive, archive/key)
    require(jobs == rows, "archive changed")
    z = margins(jobs, checked(archive/key, "logits.jsonl", "seal.json"))
    with np.load(old/"views"/(key+".npz"), allow_pickle=False) as f:
        hand = f["hand"]
        b = colors[:, 0]*hand[:, None]
        require(np.array_equal(used, hand != 0) and np.array_equal(answer(z), f["A"]) and
                np.array_equal(answer(b)[used], f["B"][used]), "MQ27 decision mismatch")
    ok = dest >= 0
    out = {}
    for name, x in dict(A=z, B=b, h=hand).items():
        values = np.zeros((len(dest), *x.shape[1:]), dtype=x.dtype)
        values[ok] = x[dest[ok]]
        out[name] = values
    require(np.sum(out["h"] != 0) == 184 and np.sum(out["h"] > 0) == 26, "tool coverage")
    return out


def refits(x, y, folds, covered, hand):
    """Return predictions only on rows excluded from each supervised fit."""
    cache = {}
    for count in (2, 3):
        for group in combinations(FOLDS, count):
            train = np.isin(folds, group)
            select = (covered if count == 2 else hand) & ~train
            w = affine(x[train], y[train, None])
            result = np.full((len(y), 2), np.nan)
            result[select] = apply(x[select], w)[..., 0]
            cache[group] = result
    return cache


def split(held, cache, views, folds, hand):
    """Only inner fits excluding both the outer fold and each calibration fold."""
    present = views["h"] != 0
    tr = np.flatnonzero(present & (folds != held))
    val = np.flatnonzero(present & (folds == held))
    s = np.full((len(folds), 2), np.nan)
    for inner in FOLDS:
        group = tuple(f for f in FOLDS if f not in (inner, held))
        use = (hand if inner == held else present) & (folds == inner)
        s[use] = cache[group][use]
    require(np.isfinite(s[tr]).all() and np.isfinite(s[hand & (folds == held)]).all(), "missing fit")
    v = dict(views, S=s)
    return tr, val, v


def nested(cache, views, folds, hand, y, budget=BUDGET):
    covered = views["h"] != 0
    require(not (covered & ~hand).any() and set(folds) == set(FOLDS), "folds or tool")
    quota = quotas(np.bincount(folds[covered], minlength=4), budget)
    output = dict(S=np.zeros((len(y), 2)), **views)
    parameters = {}
    for held in FOLDS:
        tr, val, v = split(held, cache, views, folds, hand)
        test = hand & (folds == held)
        output["S"][test] = v["S"][test]
        for key in DIRECTIONS:
            a, b = key
            fit = train_switch(v[a][tr], v[b][tr], v["h"][tr], y[tr])
            picks, estimates = choose(v[a][val], v["h"][val], fit, quota[held])
            for arm, mask in picks.items():
                output.setdefault(key+"_"+arm, np.zeros(len(y), bool))[val] = mask
            for arm, score in estimates.items():
                output.setdefault(key+"_gain_"+arm, np.zeros(len(y)))[val] = score
            parameters.update({f"fold{held}_switch_{key}_{k}": z for k, z in fit.items()})
        for key in PAIRS:
            a, b = key
            fit = train_fusion(v[a][tr], v[b][tr], y[tr])
            for arm, signs in fuse(v[a][val], v[b][val], fit).items():
                output.setdefault(key+"_fuse_"+arm, np.zeros(len(y)))[val] = signs
            parameters.update({f"fold{held}_fusion_{key}_{k}": z for k, z in fit.items()})
    require(all(np.isfinite(z).all() for z in [*output.values(), *parameters.values()]), "nonfinite")
    return output, parameters


def run(archive, source, supervised, old, dest):
    require(__debug__, "assertions required")
    pins(source, MQ16)
    pins(supervised, MQ25)
    pins(supervised/"fit", load(supervised/"fit/seal.json")["files"])
    pins(old, MQ27)
    pins(old/"views", load(old/"views/seal.json")["files"])
    require(provenance() == load(old/"views/seal.json")["sources"], "MQ27 provenance")
    jobs, common = plan(source, archive)
    rows, index, y, folds, features, _ = verify(source)
    verify_split(rows, index, folds)
    positions = alignment(jobs, common, index)
    hand = np.array([j["part"] == "hand" for j in index])
    require(np.array_equal(np.bincount(folds), [268]*4) and hand.sum() == 324, "fold sizes")
    dest.mkdir(parents=True, exist_ok=False)
    for key, model in MODELS.items():
        v = fixed(archive, old, key, jobs, positions)
        cover = v["h"] != 0
        require(np.bincount(folds[cover]).tolist() == [67, 38, 34, 45], "covered folds")
        x, _, _ = input_views(features[model], rows)
        models = refits(x, y, folds, cover, hand)
        output, params = nested(models, v, folds, hand, y)
        with np.load(supervised/"fit"/key/"pred.npz", allow_pickle=False) as f:
            require(np.array_equal(np.flatnonzero(hand), f["index"]) and
                    np.allclose(f["direct"], output["S"][hand], rtol=0, atol=1e-10), "S mismatch")
        np.savez(dest/(key+".npz"), index=np.flatnonzero(hand), common=positions[hand] >= 0,
                 **{n: z[hand] for n, z in output.items()})
        np.savez(dest/(key+"_params.npz"), **params)
        print(key, "verified 4 outer and completed 6 distinct inner fits", flush=True)
    dump(dest/"seal.json", dict(sources=identity(), budget=BUDGET, models=MODELS,
                                files={p.name: digest(p) for p in dest.glob("*.npz")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "source", "supervised", "old", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
