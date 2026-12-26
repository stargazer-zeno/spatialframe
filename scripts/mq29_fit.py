"""Fit and freeze MQ29 hand predictions from verified MQ16 and MQ28 archives.

Usage: python -B scripts/mq29_fit.py MQ16 MQ28 NEW. Writes private per-row
assignments and coefficients, including the four-input reproduction control.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import verify, load, require
from mq23_transfer import verify as pins
from mq25_data import MODELS, MQ16
from mq25_fit import input_views, verify_split, FOLDS
from mq28_fit import identity as old_code, refits, split
from mq28_heads import answer
from mq29_heads import ARMS, train, evaluate

REPORT = Path("reports/mq29_budget")
MQ28 = {"fit/seal.json": "293161b9a01bcaa7a9d4ce8dd7ad171a6d521aa0a03a754fea26cb7dc3e50403",
        "score.json": "8dbd154f31c9092a6a7d03bc955b53537a698ace3226bf5845df7327473b91e5"}


def identity():
    p = Path(__file__)
    return dict(previous=old_code(), protocol=digest(REPORT/"protocol.md"), archive=MQ28,
                scripts={f.name: digest(f) for f in
                         [p, p.with_name("mq29_heads.py"), p.with_name("mq25_score.py")]})


def nested(x, y, folds, index, a, u, h):
    """Re-fit S for all internal calibration sets, never stack global OOF scores."""
    n = len(index)
    require(len(set(index)) == n and min(index) >= 0 and max(index) < len(y), "bad indices")
    require(a.shape == u.shape == (n, 2) and h.shape == (n,)
            and np.isin(h, [-1, 0, 1]).all() and np.isfinite(a).all()
            and np.isfinite(u).all() and not u[h == 0].any(), "bad views")
    keep = np.zeros(len(y), bool)
    keep[index] = True
    order = np.zeros(len(y), int)
    order[index] = h
    cache = refits(x, y, folds, order != 0, keep)
    f = folds[index]
    out = dict(index=index, order=h, fold=f, A=a, U=u, S_raw=np.zeros_like(u, dtype=float))
    params = {}
    for k in FOLDS:
        _, _, inner = split(k, cache, dict(h=order), folds, keep)
        s = inner["S"][index]
        tr = (h != 0) & (f != k)
        test = f == k
        held = test & (h != 0)
        pars = train(s[tr], a[tr], u[tr], h[tr], y[index[tr]])
        chosen = evaluate(s[held], a[held], u[held], h[held], pars)
        params.update({f"fold{k}_{key}": v for key, v in pars.items()})
        out["S_raw"][test] = s[test]
        for name in ARMS:
            z = out.setdefault(name, np.zeros((n, 4), dtype=np.int8))
            z[test] = answer(s[test])[:, None]
            z[held] = chosen[name]
    require(all(np.isfinite(v).all() for v in [*out.values(), *params.values()]), "nonfinite")
    return out, params


def archives(source, previous):
    pins(source, MQ16)
    pins(previous, MQ28)
    meta = load(previous/"fit/seal.json")
    require(meta["sources"] == old_code() and meta["models"] == MODELS, "prior source")
    pins(previous/"fit", meta["files"])
    rows, idx, y, folds, features, _ = verify(source)
    verify_split(rows, idx, folds)
    return rows, idx, y, folds, features


def views(previous, key, idx, rows):
    with np.load(previous/"fit"/(key+".npz"), allow_pickle=False) as data:
        hand = np.flatnonzero([r["part"] == "hand" for r in idx])
        require(np.array_equal(hand, data["index"]), "hand mapping")
        c = data["common"]
        ix = hand[c]
        require(len(ix) == len({rows[i]["sha"] for i in ix}) ==
                len({idx[i]["group"] for i in ix}) == 240 and
                len({rows[i]["question"] for i in ix}) == 199, "source alignment")
        h = data["h"][c]
        f = np.array([idx[i]["fold"] for i in ix])
        require(np.bincount(f[h > 0]).tolist() == [7, 7, 6, 6] and
                np.bincount(f[h < 0]).tolist() == [60, 31, 28, 39], "hand strata")
        return ix, data["A"][c], data["B"][c]*h[:, None], h, data["S"][c], data["SB_fuse_plain"][c]


def anchor(out, s, reference):
    use = out["order"] != 0
    require(np.allclose(out["S_raw"], s, rtol=0, atol=1e-10) and
            np.all(out["anchor"][use] == reference[use, None]), "MQ28 replay")


def run(source, previous, dest):
    require(__debug__, "assertions required")
    rows, idx, y, folds, features = archives(source, previous)
    dest.mkdir(parents=True, exist_ok=False)
    for key, model in MODELS.items():
        ix, a, u, h, s, reference = views(previous, key, idx, rows)
        x, _, _ = input_views(features[model], rows)
        out, params = nested(x, y, folds, ix, a, u, h)
        anchor(out, s, reference)
        np.savez(dest/(key+".npz"), **out)
        np.savez(dest/(key+"_params.npz"), **params)
        print(key, "reproduced S and prior four-view control, sealed", len(ix), "questions")
    dump(dest/"seal.json", dict(sources=identity(), models=MODELS,
                                files={p.name: digest(p) for p in dest.glob("*.npz")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
