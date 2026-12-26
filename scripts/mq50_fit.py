"""Train MQ50 on two independent sources, using existing, verified training archives.

python -B scripts/mq50_fit.py MQ23 MQ24_INPUT MQ24_FIT MQ16 MQ8 MQ30_FIT MQ31 MQ32
    MQ37 LOWER_DATA LOWER_RESPONSE HAND_DATA HAND_RESPONSE NEW
Writes private out-of-fold predictions and training receipts. No test answers.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, checked, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq24_data import load as external, SEALS
from mq24_geometry import design
from mq24_fit import splits
from mq25_score import sign
from mq28_heads import ridge, infer
from mq30_data import labels, plan, LOWER
from mq34_joint import MODELS, frozen, reconstruct
from mq34_views import lower as lower_jobs
from mq43_views import hands
from mq46_switch import inputs, prepare
from mq49_cross import PINS
from mq50_loss import solve, predict, contrast, ARMS

DATA = "908183a4ecdc38bb4cbb0f40b6401f62befe6ffab18178ecdfc1f4ee325d88dc"
OLD = "6ac2b68101232464744dbbe967eb13d56b5d4f64adb05218db6cb641cc569213"


def code():
    root = Path(__file__).resolve().parent
    return {p.name: digest(p) for p in (root/"mq50_fit.py", root/"mq50_loss.py",
                                        root.parent/"reports/mq50_binding/protocol.md")}


def split_train(x, y, h, text, photos, sources, train, test, base):
    require(len(set(train) & set(test)) == 0 and
            all(set(k[train]).isdisjoint(k[test]) for k in (text, photos, sources)), "leak")
    beta, stats = solve(x[train], y[train], h[train], text[train], photos[train], sources[train])
    pred = predict(x[test], h[test], base[test], beta)
    rev = predict(-x[test], -h[test], base[test], beta)
    require(all(np.array_equal(pred[k], rev[k]) for k in ARMS), "candidate order")
    return pred, dict(n_train=len(train), n_test=len(test), groups=stats,
                      beta={k: v.tolist() for k, v in beta.items()})


def pose_order(original, version, rows):
    """Read order directly from the pose annotation, never from the answer."""
    root = original/version
    verify(root, {"seal.json": SEALS[version]})
    people = {p["person"]: p for p in checked(root, "people.jsonl", "seal.json")}
    result = []
    for row in rows:
        p = people[row["person"]]
        require(p["photo"] == row["photo"] and p["left"] in (0, 1)
                and p["points"] == [arm["wrist"] for arm in row["arms"]], "pose alignment")
        result.append(1-2*p["left"])
    return np.array(result)


def public_fit(original, folder, old, out):
    verify(folder, {"seal.json": DATA})
    verify(old, {"seal.json": OLD})
    for version in ("main", "offset"):
        rows = external(folder, version)
        history = checked(old, version+".jsonl", "seal.json")
        require(len(history) == len(rows) and all(i == v["index"] for i, v in enumerate(history)),
                "archived rows")
        x, fixed, _ = design(rows, 20261226, False)
        text, photos, side, target = [np.array([v[k] for v in rows])
                                       for k in ("name", "photo", "side", "target")]
        y = 2*side-1
        h = pose_order(original, version, rows)
        require(np.array_equal(h*y, 2*target-1), 'position annotation')
        require(np.isin([y, h], [-1, 1]).all(), "external order")
        base = np.zeros(len(y), int)
        table = {k: np.full(len(y), 9, np.int8) for k in ARMS}
        receipt = []
        for noun, tr, te in splits(rows, "noun"):
            tr, te = np.array(tr), np.array(te)
            pred, info = split_train(x["WAF"], y, h, text, photos, photos, tr, te, base)
            receipt.append(dict(noun=noun, purged=len(y)-len(tr)-len(te), **info))
            for k, v in pred.items():
                require((table[k][te] == 9).all(), "duplicate")
                table[k][te] = v
        for k in ("mean_hand", "WAF"):
            slots = np.array([v["pred"][k] for v in history])
            if k == "mean_hand":
                require(slots.tolist() == [v[k] for v in fixed], "baseline mismatch")
            require(np.isin(slots, [-1, 0, 1]).all(), "slots")
            table[k] = np.where(slots < 0, 0, (2*slots-1)*h)
        require(np.isin(list(table.values()), [-1, 0, 1]).all(), "missing external")
        dump(out/(version+".json"), receipt)
        np.savez(out/(version+".npz"), **table)
        print(version, len(rows), len(receipt), "folds", flush=True)


def views(jobs, response, key, name, expected):
    records = checked(response/key, "logits.jsonl", "seal.json")
    arr = np.zeros((len(jobs), 2, 10))
    pos = 0
    for j, (i, _, requests, slots) in enumerate(jobs):
        rows = records[pos:pos+len(requests)]
        pos += len(requests)
        require(all(r["i"] == i for r in rows) and
                [r["view"] for r in rows] == [v[0] for v in requests], "request order")
        scores = {r["view"]: r["scores"] for r in rows}
        if slots[name] is not None:
            arr[j] = [scores["act"+str(slots[name])+"_"+str(color)] for color in (0, 1)]
    require(pos == len(records), "extra logits")
    x = contrast(arr)
    np.testing.assert_allclose(x[:, -1], expected.mean(1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(contrast(arr[:, ::-1]), -x, atol=1e-10, rtol=0)
    return x


def read_branch(base, archive, fit, first, second, prior, cap, resp, kind, metadata):
    public, idx, folds, parts = metadata
    lower = kind == "lower"
    name = "frame" if lower else "original"
    blind = resp/"blind"
    require(digest(blind/"seal.json") == PINS[kind], "MQ48 binding")
    target = [cap, resp/"q4", resp/"q8"]
    actual, raw = inputs(blind, base, archive, public, idx, target,
                         [first, second] if lower else None, None if lower else prior)
    require(actual == kind, "wrong population")
    prepared = prepare(fit, blind, archive, public, idx, folds, parts, kind, raw)[name]
    jobs = (lower_jobs(first, second, cap, public, idx) if lower
            else hands(base, archive, prior, cap))[1]
    result = {}
    for key, (ids, d, f) in prepared.items():
        require(np.array_equal(ids, [v[0] for v in jobs]) and
                all(np.array_equal(d[k], np.repeat(d[k][:, :1], 4, axis=1))
                    for k in ("H", "BBh")), "archive prediction")
        result[key] = dict(ids=ids, x=views(jobs, resp, key, name, f["u"]),
                           h=f["h"], u=f["u"], H=d["H"][:, 0], old=d["BBh"][:, 0])
    return result


def mirror_fold(data, y, folds, part, text, photos, groups, case):
    x, h, u, fallback = (data[k] for k in ("x", "h", "u", "H"))
    require(case in ("hand", "joint") and np.isin(y, [-1, 1]).all() and
            not x[h == 0].any() and not u[h == 0].any(), "mirror data")
    bbh = np.column_stack((u*h[:, None], h))
    table = {k: np.full(len(y), 9, np.int8) for k in (*ARMS, "BBh")}
    receipt = []
    for fold in range(4):
        selection = (part == "hand") if case == "hand" else np.ones(len(y), bool)
        tr = np.flatnonzero((folds != fold) & (h != 0) & selection)
        te = np.flatnonzero(folds == fold)
        pred, info = split_train(x, y, h, text, photos, groups, tr, te, fallback)
        w = ridge(bbh[tr], y[tr])
        pred["BBh"] = np.where(h[te] == 0, fallback[te], sign(infer(bbh[te], w)))
        receipt.append(dict(fold=fold, bbh=w.tolist(), **info))
        for k, v in pred.items():
            table[k][te] = v
    table.update(H=fallback, old=data["old"],
                 raw=np.where(h == 0, fallback, sign(x[:, -1])*h))
    require(all(np.isin(v, [-1, 0, 1]).all() and np.array_equal(
        v[h == 0], fallback[h == 0]) for v in table.values()), "invalid predictions")
    print(case, "BBh changes vs frozen", int(np.sum(table["BBh"] != data["old"])), flush=True)
    return table, receipt


def verify_historical(data, fit, archive, model, public, idx, folds, gold):
    """Refit MQ30 using MQ8 training scores, then apply to the new MQ48 inputs."""
    ids, h = data["ids"], data["h"]
    _, old_u, old_h = reconstruct(archive, model, public, idx, ids[:240])
    require(np.array_equal(old_h, h[:240]), "different order")
    _, params = frozen(fit, model)
    before = np.column_stack((old_h[:, None]*old_u, old_h))
    current = np.column_stack((h[:, None]*data["u"], h))
    for k in range(4):
        tr = (folds[ids[:240]] != k) & (old_h != 0)
        te = (folds[ids] == k) & (h != 0)
        w = ridge(before[tr], gold[ids[:240]][tr])
        for row in params[f"fold{k}_BBh"]:
            np.testing.assert_allclose(w, row, rtol=0, atol=1e-10)
        require(np.array_equal(sign(infer(current[te], w)), data["old"][te]), "frozen BBh replay")
    print(model, "historical BBh reproduced", flush=True)


def run(original, folder, old, base, archive, fit, first, second, prior, lc, lr, hc, hr, out):
    require(__debug__, "assertions required")
    src = code()
    out.mkdir()
    public_fit(original, folder, old, out)
    meta = plan(base)
    public, idx, folds, parts = meta
    batches = [read_branch(base, archive, fit, first, second, prior, cap, resp, kind, meta)
               for kind, cap, resp in (("hand", hc, hr), ("lower", lc, lr))]
    gold = labels(idx, ("hand",))+labels(idx, LOWER)
    shared = {}
    for model in MODELS:
        data = {k: np.concatenate([b[model][k] for b in batches]) for k in batches[0][model]}
        ids = data["ids"]
        require(len(set(ids)) == len(ids) == 609, "population")
        for field in ("ids", "h"):
            require(np.array_equal(shared.setdefault(field, data[field]), data[field]), "alignment")
        args = [np.array([r[i][k] for i in ids]) for r, k in
                [(public, "question"), (public, "sha"), (idx, "group")]]
        verify_historical(data, fit, archive, model, public, idx, folds, gold)
        for case in ("hand", "joint"):
            name = case+"_"+model
            pred, receipt = mirror_fold(data, gold[ids], folds[ids], parts[ids], *args, case)
            np.savez(out/(name+".npz"), ids=ids, h=data["h"], **pred)
            dump(out/(name+".json"), receipt)
            print(name, len(ids), "rows", [v["n_train"] for v in receipt], flush=True)
    require(src == code(), "code changed")
    dump(out/"seal.json", dict(code=src, external=DATA, mirror=PINS, verified_identity=False,
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "folder", "old", "base", "archive", "fit", "first", "second", "prior",
                 "lc", "lr", "hc", "hr", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
