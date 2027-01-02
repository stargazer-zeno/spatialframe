"""Freeze MQ175 calls, outcomes and costs without training labels.

python -B scripts/mq175_lock.py RUNS NEW_DIR
Only budget.json is aggregate. Inputs are immutable MQ16/121/122/138 archives.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq30_data import components, plan
from mq77_inputs import seal, load
from mq77_policy import require
from mq138_lock import early, execute, REF, TABLE, PAID, FIELDS
from mq150_data import run, MIRROR, same, sealed, array
import mq175_policy as p

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq175_review/protocol.md"
PIN = "fe0b9366897a64e72af564ed1068ab0c4979d216407bc1bf16217dca11e0463f"


def compact(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def identity():
    require(digest(PROTOCOL) == PIN, "protocol")
    return [PIN, MIRROR, REF, TABLE, digest(Path(p.__file__)), digest(Path(__file__))]


def roster(root):
    path = run(root, "138_integrated")
    d, rows, v = sealed(path, MIRROR)
    c = array(path/"blind/costs.npz")
    ids = d["ids"]
    public, meta, folds, part = plan(run(root, "16_body"))
    require(len(ids) == 609 and np.all(np.diff(ids) > 0) and
            0 <= ids[0] <= ids[-1] < len(public), "review roster")
    same(d["sha"], [public[i]["sha"] for i in ids])
    same(d["part"], part[ids])
    same(d["source"], [meta[i]["group"] for i in ids])
    same(d["group"], components(public, meta)[ids])
    same([len(set(d["sha"])), len(set(d["group"])),
          len(set(zip(d["group"], folds[ids])))], [609, 484, 484])
    bank = early(run(root, "121_body"), REF)
    ix = bank["ids"].argsort()
    bank = {k: x[ix] for k, x in bank.items()}
    for k in ("ids", "part", "sha", "group"):
        same(bank[k], d[k])
    fees = load(run(root, "122_lazy")/"tokenwork/table.json", TABLE)["rows"]
    table = {r["i"]: r for r in fees}
    require(len(fees) == len(table) == 609 and set(ids) == set(table), "fee keys")
    for arm in p.SOURCES:
        votes, work = execute(arm, rows[arm], d, bank, table)
        same(votes, v[arm])
        same(work, c[arm])
    same(rows["L"], rows["X"])
    kind = np.array([r["kind"] for r in rows["Full"]])
    active = ~np.isin(kind, PAID)
    paired = np.array([r["kind"] == "original" for r in rows["X"]])
    restored = np.array([r["kind"] == "restored" for r in rows["M"]])
    same(paired, bank["h"] != 0)
    same(v["L"][:, :2], v["X"][:, :2])
    for mark in ("X", "L"):
        same(v[mark][~paired], v["D"][~paired])
        same(c[mark][~paired, :6], c["D"][~paired, :6])
    same(c["Full"][active, :6], np.zeros((322, 6), int))
    same([active.sum(), (paired & active).sum(), (restored & active).sum(),
          (kind == "restored").sum()], [322, 212, 17, 6])
    require(not (restored & paired).any(), "disjoint candidates")
    return dict(ids=ids, sha=d["sha"], part=d["part"], group=d["group"], kind=kind,
                active=active, paired=paired, restored=restored, fold=folds[ids],
                votes=np.stack([v[k] for k in p.SOURCES], axis=1),
                price=np.stack([c[k] for k in p.SOURCES], axis=1))


def freeze(root, out):
    versions = identity()
    x = roster(root)
    use, paired = x["active"], x["paired"]
    picks = p.designs(use, x["sha"])
    info = dict(order=p.MODELS, fields=p.COST, source_fields=FIELDS, costs={}, early={},
                routes=dict(Counter(x["kind"])), active_parts=dict(Counter(x["part"][use])),
                n=len(use), groups=len(set(x["group"])), tools=int(use.sum()),
                marked=int((use & paired).sum()), direct=int((use & ~paired).sum()),
                previously_restored=int((use & x["restored"]).sum()))
    answers, fees, skips = {}, {}, {}
    for k, z in picks.items():
        raw = k.startswith("raw_")
        a, b = p.materialize(x["votes"], x["price"], z, raw)
        if not raw:
            require(not z[~use].any(), "changed paid path")
        if k.endswith("_stagger1"):
            same(p.majority(a), np.repeat(p.majority(answers["Full"]), 3, 1))
        if k.endswith("_stagger2"):
            skip, save = p.early(z, a, answers["Full"][:, 0], use, b)
            skips[k] = skip
            info["early"][k] = dict(saved_by_model=skip.sum((0, 1)).tolist(),
                 saved=save.sum((0, 1)).tolist(), after=(b-save).sum((0, 1)).tolist())
        answers[k], fees[k] = a, b
        info["costs"][k] = dict(rounds=b.sum(0).tolist(), total=b.sum((0, 1)).tolist())
    for left, right in p.comparisons():
        same(np.sort(picks[left], 1), np.sort(picks[right], 1))
        same(np.sort(answers[left], 1), np.sort(answers[right], 1))
        same(fees[left].sum(1), fees[right].sum(1))
        if left.endswith("_mixed"):
            same(answers[left][~paired], answers[right][~paired])
    for key in p.SOURCES[1:]:
        for j in (1, 2):
            same(fees[key+"_sync"+str(j)].sum((0, 1))[[0, 2, 4]], [3*574+2*j*322]*3)
    out.mkdir()
    for name, obj in (("roster", x), ("calls", picks), ("answers", answers),
                      ("fees", fees), ("skips", skips)):
        np.savez_compressed(out/(name+".npz"), **obj)
    compact(out/"budget.json", info)
    dump(out/"seal.json", dict(versions=versions, files={a.name: digest(a) for a in out.iterdir()}))
    print(info["routes"], len(picks), "designs")
    print(info["early"])
    print("sealed", digest(out/"seal.json"))


def frozen(path, pin):
    check = seal(path, pin)
    require(check["versions"] == identity(), "archive or code changed")
    return tuple(array(path/(key+".npz")) for key in ("roster", "calls", "answers", "fees", "skips"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    freeze(args.runs, args.out)
