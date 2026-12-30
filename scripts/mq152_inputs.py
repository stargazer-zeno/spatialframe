"""Build the MQ152 training replay for CPU controls and separate GPU pilots.

python -B scripts/mq152_inputs.py RUNS NEW_DIRECTORY
Outputs numeric tensors, preference targets for the original folds and a seal.
HICO references and raw images are neither copied nor used to fit the heads.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq72_agent import RULES, parse
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import PINS
import mq151_data as data
import mq151_rank as rank

TRIAL = "b643bfc4d8142876a5d05840d5eeae92389a42cae5ba0ae103043f8c5872786e"
POSE = "aadc26a9347f6f8c55cc771f112660a6c41a24eeec3c130ca0b2707503ba78f7"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq152_set/protocol.md"
CODES = (*RULES, "object", "depth", "cross", "other")
PANELS = ("visor", "source", "transfer", "crossed")


def previous(root):
    prior = data.run(root, "151_binding")/"a"
    meta = seal(prior/"fit", TRIAL)
    require(seal(prior/"inputs", meta["inputs"])["code"] == meta["code"], "ledger")
    for k, stamp in meta["code"].items():
        base = PLAN.parent.parent/"mq151_binding" if k.endswith(".md") else Path(__file__).parent
        require(digest(base/k) == stamp, "historical code")
    return prior


def relative(moves, features):
    """Compare to candidates sharing an object and those sharing a hand."""
    require(len(set(moves)) == len(moves) == len(features), "candidate identity")
    rows = []
    for i, a in enumerate(moves):
        blocks = []
        for col in (0, 1):
            ix = [j for j, b in enumerate(moves) if j != i and a[col] == b[col]]
            peer = features[ix] if ix else features[i:i+1]
            blocks.extend([features[i]-peer.mean(0), features[i]-peer.max(0)])
        rows.append(np.concatenate(blocks))
    return np.stack(rows)


def actions(items, refs=None):
    ids = np.array([i for i, x in enumerate(items) if rank.available(x)])
    entries = [rank.design(items[i]) for i in ids]
    width = max(len(m) for m, _ in entries)
    n = len(ids)
    x = np.zeros((n, width, 22))
    mask = np.zeros((n, width), bool)
    ctx = np.zeros((n, width, 88))
    mapping = np.zeros((n, width, 2), int)
    label = np.zeros((n, width), bool)
    for i, (j, (moves, a)) in enumerate(zip(ids, entries, strict=True)):
        end = len(moves)
        require(moves[0] == tuple(items[j]["base"]) and end == 2*len(items[j]["boxes"]), "pool")
        mask[i, :end] = True
        mapping[i, :end] = moves
        x[i, :end] = a
        ctx[i, :end] = relative(moves, a)
        if refs is not None:
            r = refs[j]
            label[i, :end] = [r["overlap"][p] >= .5 and s in r["valid"] for p, s in moves]
    result = dict(ids=ids, x=x, mask=mask, extra=ctx, moves=mapping)
    if refs is not None:
        group = [refs[j]["group"] for j in ids]
        folds = [refs[j]["fold"] for j in ids]
        require(len(set(group)) == len(set(zip(group, folds))) == 23 and len(set(folds)) == 4, "VISOR")
        result.update(fold=np.array(folds), y=label)
    return result


def mirror(root, previous_folder):
    z = array(previous_folder/"mirror.npz")
    routes = load(previous_folder/"routes.json")
    old = data.run(root, "69_agent")/"data"
    seal(old, PINS["body"])
    meta = array(old/"meta.npz")
    ix = np.argsort(meta["ids"])
    geom = data.run(root, "72_program")/"observe"
    seal(geom, POSE)
    bank = {k: v[ix] for k, v in array(geom/"bank.npz").items()}
    data.same(meta["ids"][ix], z["ids"])
    for k in ("part", "group"):
        data.same(bank[k], z[k])
    y, fold = data.mirror_truth(root, z)
    data.same(bank["fold"], fold)
    public = data.plan(data.run(root, "16_body"))[0]
    data.same(bank["text"], [public[i]["question"] for i in z["ids"]])
    ids = np.array([i for i, r in enumerate(routes) if r["kind"] == "original"])
    data.same(bank["h"][ids], [routes[i]["order"] for i in ids])
    require(len(ids) == 223 and np.all(rank.budget(z, "D")[ids]), "original route cap")
    base = np.stack([rank.pre_read(routes[i], z["part"][i]) for i in ids])
    codes = np.array([CODES.index(parse(bank["text"][i])) for i in ids])
    context = np.column_stack((base, np.eye(len(CODES))[codes]))
    fields = bank["tools"][ids].astype(float)
    fields[:, :, 1] /= 180.
    require(not np.isinf(fields).any(), "measurements")
    measured = np.concatenate((np.nan_to_num(fields), np.isfinite(fields)), axis=2)
    x = np.concatenate((measured, np.repeat(context[:, None, :], 2, axis=1)), axis=2)
    require(x.shape[:2] == (223, 2) and np.isfinite(x).all(), "measurements")
    gains = (z["D"][ids] == y[ids, None]).astype(int) - (z["Full"][ids] == y[ids, None]).astype(int)
    return dict(x=x, mask=np.ones(x.shape[:2], bool), ids=ids, codes=codes, fold=fold[ids],
                delta=gains, base=base, context=context)


def build(root, out):
    prior = previous(root)
    folder = prior/"inputs"
    items = load(folder/"inputs.json")
    refs, _ = data.visor_truth(root, items["visor"])
    out.mkdir()
    for k in PANELS:
        row = actions(items[k], refs if k == "visor" else None)
        np.savez(out/(k+".npz"), **row)
        print(k, len(items[k]), row["x"].shape)
    m = mirror(root, folder)
    np.savez(out/"mirror.npz", **m)
    print("mirror", m["x"].shape, "object", int(sum(m["codes"] == CODES.index("object"))))
    dump(out/"seal.json", dict(parent=TRIAL, plan=digest(PLAN), code=digest(Path(__file__)),
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out/"seal.json"))


def checked(folder, pin):
    meta = seal(folder, pin)
    require(meta["parent"] == TRIAL and meta["plan"] == digest(PLAN)
            and meta["code"] == digest(Path(__file__)), "version")
    return {k: array(folder/(k+".npz")) for k in (*PANELS, "mirror")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    build(a.runs, a.out)
