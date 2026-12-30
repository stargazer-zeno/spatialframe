"""Score MQ167 only after the out-of-fold decisions are sealed.

python -B scripts/mq167_score.py RUNS BLIND PIN FIT FIT_PIN NEW.json
Reports fixed prediction contrasts and a separate same-sample diagnostic ceiling.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq77_policy import require
from mq101_audit import answers
from mq150_data import run, same
from mq158_score import Interval, SEED, REPS
from mq167_lock import frozen
from mq167_fit import fitted, learn
from mq167_policy import NAMES, strata, SEED as PLAN_SEED, REPS as PLAN_REPS

MODELS = ("q4", "q8", "iv")


def slices(z, fixed):
    a = z["active"]
    g, d = (z["kind"] == k for k in ("geometry", "depth"))
    full = z["full"]
    by = dict(active=a, geometry=g, depth=d, no_foot=a & (z["part"] != "foot"),
              no_up=a & ~(g & (z["code"] == "up")))
    for k in ("hand", "foot", "leg"):
        by[k] = a & (z["part"] == k)
    for f in range(4):
        by[f"fold_{f}"] = a & (z["fold"] == f)
    for k, m, _ in strata(z):
        by[k] = m
    for code in sorted(set(z["code"][g])):
        by["g_"+code] = g & (z["code"] == code)
    for s in (1, -1):
        by["d_"+str(s)] = d & (full[:, 1] == s)
    for j in (True, False):
        for s in (True, False):
            key = ("same" if j else "other") + "_column_" + ("same" if s else "other") + "_sign"
            by[key] = a & ((full[:, 0] == fixed[:, 0]) == j) & ((full[:, 1] == fixed[:, 1]) == s)
    return by


def compare(y, full, other):
    ok, base = full == y, other == y
    return dict(n=len(y), full=int(sum(ok)), other=int(sum(base)), missing=int(sum(full == 0)),
                other_missing=int(sum(other == 0)), changed=int(sum(full != other)),
                fixed=int(sum(ok & ~base)), harmed=int(sum(base & ~ok)), net=int(sum(ok)-sum(base)))


def row(z, y, mask, methods, boot=False):
    target = y[mask]
    full = z["full"][mask, 2]
    group = z["group"][mask]
    n = len(target)
    out = dict(groups=len(set(group)), n=n)
    if boot and n:
        interval = Interval(group)
    for k, v in methods.items():
        r = compare(target, full, v[mask])
        if boot and n:
            r.update(interval.compare(full == target, v[mask] == target))
        out[k] = r
    return out


def full_set(z, y, methods):
    base = z["votes"]
    live = z["active"]
    interval = Interval(z["group"])
    counts = dict(Full=(base == y[:, None]).sum(0).tolist())
    missing = dict(Full=(base == 0).sum(0).tolist())
    changes = {}
    for k, v in methods.items():
        pred = base.copy()
        pred[live] = v[live, None]
        same(pred[~live], base[~live])
        counts[k] = (pred == y[:, None]).sum(0).tolist()
        missing[k] = (pred == 0).sum(0).tolist()
        delta = (base == y[:, None]).astype(int)-(pred == y[:, None]).astype(int)
        same(delta, np.repeat(delta[:, :1], len(MODELS), axis=1))
        changes[k] = compare(y, base[:, 0], pred[:, 0])
        changes[k].update(interval.compare(base[:, 0] == y, pred[:, 0] == y))
    for k in changes:
        # Absolute accuracy and abstention can differ by model outside the active set.
        for key in ("full", "other", "missing", "other_missing"):
            del changes[k][key]
    return dict(models=MODELS, counts=counts, missing=missing, changes=changes)


def diagnostic(z, y):
    """Do not use these oracle rules as out-of-fold decisions."""
    rows = {}
    for k, mask, cols in strata(z):
        x = z["x"][mask][:, cols]
        pred, info = learn(x, y[mask], x, cols)
        same(info["hits"], int(sum(pred[:, 2] == y[mask])))
        del info["held"]
        info["semantic"] = int(sum(z["full"][mask, 2] == y[mask]))
        rows[k] = info
    return dict(cells=rows, max_fixed=sum(v["hits"] for v in rows.values()),
                semantic=sum(v["semantic"] for v in rows.values()))


def score(root, blind, pin, fit, fit_pin, out):
    require(not out.exists() and (SEED, REPS) == (PLAN_SEED, PLAN_REPS), "output or seed")
    z = frozen(blind, pin)
    fixed, _ = fitted(fit, fit_pin, pin)
    active = z["active"]
    same(fixed[:, 2] != 0, active)
    pos = np.zeros(len(active), int)
    pos[active] = z["x"][active, z["full"][active, 0]]
    same(pos*z["full"][:, 1], z["full"][:, 2])
    methods = dict(fixed=fixed[:, 2], naive=z["naive"][:, 2], positive=pos)
    for v in methods.values():
        same(abs(v), active.astype(int))
    by = slices(z, fixed)
    same([sum(by[k]) for k in ("active", "no_foot", "no_up")], [214, 81, 127])
    y, photos = answers(run(root, "16_body"), z["ids"])
    require(photos == set(z["sha"]) and np.isin(y, (-1, 1)).all(), "outcome identities")
    res = {k: row(z, y, m, methods, i < 12) for i, (k, m) in enumerate(by.items())}
    totals = full_set(z, y, methods)
    for name, item in totals["changes"].items():
        require(item["net"] == res["active"][name]["net"], "dilution check")
    ceiling = diagnostic(z, y)
    require(ceiling["semantic"] == res["active"]["fixed"]["full"], "diagnostic set")
    dump(out, dict(seed=SEED, repetitions=REPS, columns=NAMES, sections=res,
                   total=totals, in_sample_only=ceiling))
    for k in ("active", "geometry", "depth", "no_foot", "no_up"):
        print(k, res[k]["fixed"])
    print("full denominator", totals["counts"])
    print("in-sample only", ceiling["semantic"], ceiling["max_fixed"])
    print("summary", digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "blind", "pin", "fit", "fit_pin", "out"):
        cli.add_argument(key, type=str if "pin" in key else Path)
    args = cli.parse_args()
    score(args.runs, args.blind, args.pin, args.fit, args.fit_pin, args.out)
