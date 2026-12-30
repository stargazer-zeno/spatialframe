"""Train the MQ167 fixed signed lists on exact per-fold training whitelists.

python -B scripts/mq167_fit.py RUNS BLIND PIN NEW_FOLDER
Writes local out-of-fold decisions and access receipts. Lists are aggregate.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import DATA, digest, dump
from mq30_data import decode, plan
from mq77_inputs import load, seal
from mq77_policy import require
from mq150_data import run, same, array
from mq167_lock import bind, frozen
from mq167_policy import partition, strata, solve, apply, NAMES


def whitelist(z, f, tr, te, keys):
    expected, held = partition(z, f)
    same(expected, tr)
    same(held, te)
    allowed = keys[tr].tolist()
    require(len(set(allowed)) == len(tr) and
            set(allowed).isdisjoint(keys[(z["fold"] == f) | ~z["active"]]), "answer access")
    return allowed


def learn(x, y, x_test, cols):
    hits, rules = solve(x, y)
    pred = apply(x_test, rules)
    require((pred[:, 0] >= 0).all(), "no admitted evidence")
    pred[:, 0] = cols[pred[:, 0]]
    info = dict(hits=hits, train=len(y), held=len(x_test),
                order=[[NAMES[cols[j]], s] for j, s in rules])
    return pred, info


def fold_prediction(z, tr, te, y):
    require(len(tr) == len(y) and not set(tr) & set(te), "fold overlap")
    out = np.zeros((len(te), 3), int)
    info = {}
    for k, rows, cols in strata(z):
        a, b = rows[tr], rows[te]
        x = z["x"][:, cols]
        out[b], info[k] = learn(x[tr[a]], y[a], x[te[b]], cols)
    require(np.isin(out[:, 2], (-1, 1)).all(), "incomplete test partition")
    return out, info


def fit(root, blind, pin, out):
    z = frozen(blind, pin)
    for k, ref in bind(root).items():
        same(z[k], ref)
    _, idx, _, _ = plan(run(root, "16_body"))
    keys = np.array([idx[i]["id"] for i in z["ids"]])
    gold = DATA/"train_gold.jsonl"
    target = load(DATA/"manifest.json")["outputs"][gold.name]
    require(digest(gold) == target, "training source")
    out.mkdir()
    pred = np.zeros_like(z["full"])
    pred[:, 0] = -1
    folds, access = [], []
    for f in range(4):
        tr, te = z[f"tr{f}"], z[f"te{f}"]
        allowed = whitelist(z, f, tr, te, keys)
        with gold.open("rb") as stream:
            ans = decode(stream, set(allowed))
        y = np.array([ans[k] for k in allowed])
        pred[te], info = fold_prediction(z, tr, te, y)
        folds.append(info)
        access.append(dict(fold=f, train=len(tr), held=len(te),
                           keys=sha256("\n".join(allowed).encode()).hexdigest()))
        print("fold", f, len(tr), len(te), "differences", int(sum(pred[te, 2] != z["full"][te, 2])))
        del ans, y
    same(np.array([a["train"] for a in access]), [170, 158, 165, 149])
    same(pred[:, 2] != 0, z["active"])
    frozen(blind, pin)
    require(digest(gold) == target, "source changed")
    dump(out/"access.json", access)
    dump(out/"lists.json", folds)
    np.savez(out/"outcomes.npz", fixed=pred)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), source=pin, training=target,
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def fitted(out, pin, parent):
    meta = seal(out, pin)
    require(meta["source"] == parent and meta["code"] == digest(Path(__file__))
            and meta["training"] == load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]
            and set(meta["files"]) == {"access.json", "lists.json", "outcomes.npz"}, "fit version")
    return array(out/"outcomes.npz")["fixed"], load(out/"lists.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("blind", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    fit(args.runs, args.blind, args.pin, args.out)
