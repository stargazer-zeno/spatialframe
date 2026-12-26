"""Nested, single-image MQ25 readouts on frozen MQ16 training features.

Usage: python -B scripts/mq25_fit.py MQ16 AUX NEW. AUX comes from mq25_data.
Outputs private outer parameters and predictions, with a seal before scoring.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_features import MODES
from mq16_fit import require, verify
from mq23_transfer import verify as pins
from mq25_data import locked, MODELS, MQ16, SEED, sources
from mq25_heads import first_layer, project, polynomial, diagnostics, DRAWS
from mq25_stack import stack, infer

FOLDS = (0, 1, 2, 3)


def code():
    p = Path(__file__)
    return dict(sources(), **{f.name: digest(f) for f in [p]+[p.with_name("mq"+n+".py")
                for n in ("25_heads", "25_stack", "16_fit", "16_features", "16_data")]})


def verify_split(rows, idx, folds):
    for values in ([r["question"] for r in rows], [r["sha"] for r in rows], [j["group"] for j in idx]):
        owner = {}
        for key, k in zip(values, folds):
            require(k == owner.setdefault(key, k), "source leakage")


def input_views(archive, rows):
    h = archive[0]
    x = np.stack([h[MODES.index(k), :, -1] for k in ("native", "swap")], 1).astype(float)
    roll = h[MODES.index("r"), :, -1].astype(float)
    first = {}
    canonical = [first.setdefault((r["question"], tuple(r["options"])), i) for i, r in enumerate(rows)]
    text = h[MODES.index("text"), canonical, -1].astype(float)
    return x, roll, text


def predict(query, params):
    """Apply saved parameters to one or more single-view rows, without metadata."""
    heads = {k: params[k] for k in ("supervised", "smooth", "factors")}
    shared, uv, _ = project(np.atleast_2d(query), heads)
    return infer(shared, uv[:, 0], {k[5:]: v for k, v in params.items() if k.startswith("meta_")})


def prepare(x, y, hand, tags, folds, group):
    use = np.isin(folds, group)
    heads = first_layer(x[use], y[use], hand[use], tags[use], group)
    return use, heads


def nested(x, y, hand, tags, folds, roll, text, save):
    """Two-fold fits can be reused for both disjoint validation blocks."""
    inner = {}
    for group in combinations(FOLDS, 2):
        used, heads = prepare(x, y, hand, tags, folds, group)
        for k in FOLDS:
            if k not in group:
                select = hand & (folds == k)
                require(not (select & used).any(), "inner overlap")
                a, b, _ = project(x[select].reshape(-1, x.shape[-1]), heads)
                inner[group, k] = a, b
    records = []
    meta = []
    for held in FOLDS:
        group = tuple(k for k in FOLDS if k != held)
        used, heads = prepare(x, y, hand, tags, folds, group)
        inner_keys = [(tuple(f for f in group if f != k), k) for k in group]
        calibration = tuple(np.concatenate([inner[key][j] for key in inner_keys]) for j in (0, 1))
        target = np.concatenate([y[hand & (folds == k)] for k in group])
        test = np.flatnonzero(hand & ~used)
        query = x[test].reshape(-1, x.shape[2])
        a, b, null = project(query, heads)
        scores, randomized, params, power = stack(calibration, (a, b), target)
        model = dict(supervised=heads["supervised"], smooth=heads["smooth"],
                     factors=heads["factors"][:1], **{"meta_"+k: v for k, v in params.items()})
        replay = predict(query, model)
        require(all(np.allclose(v, scores[k], rtol=0, atol=1e-9) for k, v in replay.items()),
                "deployment mismatch")
        np.savez(save/f"fold{held}.npz", **model)
        scores["quadratic"] = polynomial(x[used], y[used], query)
        extra = diagnostics(x[used], tags[used], roll[used], text[used], x[test], text[test])
        scores.update({"uv": b[:, 0], "null_mean": null, "permuted": randomized.transpose(1, 0, 2)})
        result = {k: v.reshape(len(test), 2, *v.shape[1:]) for k, v in scores.items()}
        result.update(extra, index=test)
        require(all(np.isfinite(v).all() for v in result.values()), "nonfinite prediction")
        records.append(result)
        z = heads["factors"]
        meta.append(dict(held=held, n_train=int(used.sum()), train_hands=len(target),
                         n_test=len(test), auxiliary=z.shape[1], power=power[0],
                         slope=float(params["free"][-1]), used_slope=float(params["product"][-1]),
                         shuffled_fraction=float((z[1:, :, 1] != z[0, :, 1]).mean())))
    order = np.argsort(np.concatenate([r["index"] for r in records]))
    prediction = {k: np.concatenate([r[k] for r in records])[order] for k in records[0]}
    require(np.array_equal(prediction["index"], np.flatnonzero(hand)), "hand order")
    np.savez(save/"pred.npz", **prediction)
    return meta


def run(source, aux, dest):
    if not __debug__:
        raise RuntimeError("use assertions")
    tags = locked(aux)
    pins(source, MQ16)
    rows, idx, y, folds, archives, _ = verify(source)
    verify_split(rows, idx, folds)
    hand = np.array([r["part"] == "hand" for r in idx])
    dest.mkdir(parents=True, exist_ok=False)
    summary = {}
    for key, model in MODELS.items():
        folder = dest/key
        folder.mkdir()
        x, roll, text = input_views(archives[model], rows)
        summary[key] = nested(x, y, hand, tags[key], folds, roll, text, folder)
        print(key, "sealed predictions", hand.sum(), "with", DRAWS, "permutations", flush=True)
    dump(dest/"seal.json", dict(files={str(p.relative_to(dest)): digest(p)
                                       for p in sorted(dest.glob("*/*.npz"))},
                                aux=digest(aux/"seal.json"), code=code(), seed=SEED, folds=summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "aux", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
