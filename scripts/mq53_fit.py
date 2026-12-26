"""Audit inherited predictors or cross-fit all MQ53 training readouts.

python -B scripts/mq53_fit.py BASE INPUT MQ49_BLIND MQ50_FINAL NEW
The default action checks the historical predictions without opening labels.
To train, append --fit ARCHIVE Q4_SMOKE Q4_TRAIN Q8_SMOKE Q8_TRAIN (run dirs).
All per-row outputs and coefficients stay local.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq28_heads import infer, ridge
from mq30_data import components, plan, labels, LOWER
from mq52_readout import ARMS, cross_fit
from mq53_vision import INPUT, WIDTH, records, replay, code as vision_code

PRIOR = "2b6bdd7d23a1801d407304fb0311260fae5ddd8f991d75dd7590a002cc875146"
FITTED = "7a4bbc9766bac1d20af95d56a704deab3727fa93c4998072b20ffe9b04ea7dd6"


def source():
    root = Path(__file__).resolve().parent
    return vision_code() | {k: digest(root/k) for k in ("mq53_fit.py", "mq52_readout.py",
        "mq30_data.py", "mq28_heads.py", "mq25_score.py")}


def join_donors(c, ids, rows):
    """Also connect all question sources reused by the wrong-question control."""
    pos = {i: n for n, i in enumerate(ids)}
    out = c.copy()
    for n, r in enumerate(rows):
        j = r["donor"]
        if r["uv"] and j is not None:
            require(j in pos and rows[pos[j]]["fold"] == r["fold"], "mismatched donor split")
            out[out == out[pos[j]]] = out[n]
    return out


def baseline(key, blind, old, ids, folds, use, gold=None):
    """Check old H, tool order and joint BBh from sealed margins and fold parameters."""
    for path, pin in [(blind, PRIOR), (old, FITTED)]:
        require(digest(path/"seal.json") == pin, "wrong baseline")
        verify(path, load(path/"seal.json")["files"])
    v = {k: [] for k in ("index", "h", "u", "H")}
    for branch in ("original", "frame"):
        with np.load(blind/(branch+"_"+key+".npz"), allow_pickle=False) as data:
            for k in v:
                v[k].append(data[k])
    lookup = {int(i): j for j, i in enumerate(np.concatenate(v["index"]))}
    require(len(lookup) == len(ids) == 609 and set(lookup) == set(ids), "old ids")
    order = [lookup[i] for i in ids]
    h, u, H = (np.concatenate(v[k])[order] for k in ("h", "u", "H"))
    require(np.array_equal(use, h != 0) and not u[~use].any() and np.isin(h, [-1, 0, 1]).all(),
            "pose coverage")
    x = np.column_stack([h[:, None]*u, h])
    H = H[:, 0]
    bbh = H.copy()
    prior = load(old/("joint_"+key+".json"))
    for f in range(4):
        train, test = (folds != f) & use, (folds == f) & use
        params = np.asarray(prior[f]["bbh"])
        require(prior[f]["fold"] == f and prior[f]["n_train"] == int(train.sum()), "fit size")
        if gold is not None:
            np.testing.assert_allclose(ridge(x[train], gold[train]), params, atol=1e-10, rtol=0)
        bbh[test] = sign(infer(x[test], params))
    with np.load(old/("joint_"+key+".npz"), allow_pickle=False) as prev:
        for k, values in (("ids", ids), ("h", h), ("H", H), ("BBh", bbh)):
            require(np.array_equal(prev[k][order], values), "replay "+k)
    return h, H, bbh


def align(inputs, key, metadata):
    public, idx, folds, parts = metadata
    rows, pairs = records(inputs, key, "train")
    ids = np.array([r["i"] for r in rows])
    use = np.array([bool(r["uv"]) for r in rows])
    require(len(np.unique(ids)) == 609 and np.array_equal(parts[ids], [r["part"] for r in rows])
            and np.array_equal(folds[ids], [r["fold"] for r in rows]), "cohort")
    c = components(public, idx)[ids]
    linked = join_donors(c, ids, rows)
    for group in (c, linked):
        require(all(len(set(folds[ids][group == j])) == 1 for j in set(group)), "fold overlap")
    xy = np.asarray([np.asarray(r["uv"])/r["grid"][::-1] for r in pairs])
    require(np.isfinite(xy).all() and (xy >= 0).all() and (xy < 1).all() and
            (xy[:, 0, 0] < xy[:, 1, 0]).all(), "geometry")
    return rows, ids, use, c, linked, xy


def fit_all(base, inputs, blind, old, out, fit=None):
    before = source()
    meta = plan(base)
    out.mkdir()
    table, pilots = {}, {}
    if fit is not None:
        archive, *folders = fit
        for j, k in enumerate(WIDTH):
            pilot, full = folders[2*j:2*j+2]
            for p in (pilot, full):
                require((p/"exit").read_text().strip() == "0", "unsuccessful capture")
            table[k] = replay(full/"run", k, "train", inputs, archive, pilot/"run")
            pilots[k] = [digest(p/"run/seal.json") for p in (pilot, full)]
    # Labels become available only after both independent archives have been verified.
    gold = labels(meta[1], ("hand",))+labels(meta[1], LOWER) if fit is not None else None
    stats, common = {}, {}
    for key in WIDTH:
        rows, ids, use, c, linked, xy = align(inputs, key, meta)
        folds = meta[2][ids]
        h, H, bbh = baseline(key, blind, old, ids, folds, use, None if gold is None else gold[ids])
        for k, v in (("ids", ids), ("order", h), ("positions", xy)):
            require(np.array_equal(common.setdefault(k, v), v), "inconsistent "+k)
        report = []
        for f in range(4):
            test = folds == f
            report.append(dict(fold=f, all=int(test.sum()), fit=int((use & ~test).sum()),
                available=int((test & use).sum()), fallback=int((test & ~use).sum()),
                groups=len(set(c[test])), linked_groups=len(set(linked[test])),
                parts=dict(Counter(str(z) for z in meta[3][ids][test]))))
        stats[key] = dict(folds=report, replay=True, changed_from_H=int((bbh != H).sum()))
        print(key, "replay OK", [(s["fit"], s["available"]) for s in report])
        if gold is not None:
            predictions, heads = cross_fit(table[key], xy, h, gold[ids], H, folds, c, np.flatnonzero(use))
            require(set(predictions) == set(ARMS) and
                    all(np.array_equal(v[~use], H[~use]) for v in predictions.values()), "fallback")
            np.savez(out/(key+".npz"), ids=ids, h=h, H=H, BBh=bbh, **predictions)
            dump(out/(key+"_heads.json"), heads)
    require(source() == before, "source changed")
    dump(out/"audit.json", stats)
    dump(out/"seal.json", dict(source=before, historical=FITTED, input=INPUT, training=fit is not None,
        captures=pilots, files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "inputs", "blind", "old", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fit", nargs=5, type=Path)
    fit_all(**vars(parser.parse_args()))
