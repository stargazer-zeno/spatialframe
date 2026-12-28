"""Audit sealed MQ99 logits, linked-group inference and disagreements on train.

python -B scripts/mq99_recount.py MQ91_RUN MQ16_RUN PREP_RUN GPU_RUN NEW.json
Uses MQ91's independent reader and grouped resampler, never MQ99's decoder
or scorer. Emits aggregates only. Read answers after predictions are verified.
"""
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import labels, LOWER, plan
from mq91_check import (check, comparison, load, manifest, REV, SEED, signed,
                        verify_design, verify_log, verify_seals)
from mq91_views import sample
from mq99_design import PLAN, PREV, RAW

SPEC = "bd95530f71ec0a436b5aa9812475429c60ca15f7fc7d5d6e5692a1fe13e0bbda"
PREP = "d2911ba7986bc8e20764e153a10369fb9b1ee8839df4468964273c1f6a6c59ea"
WIRE = "573382098ed445472f2ac3014bfdc79003fd6ec7f98927ddcfb45e56e5f22935"
ORDER = ["X00", "M00", "X01", "M01", "X10", "M10", "X11", "M11"]
VIEWS = {"red_first": (0, 1), "blue_first": (2, 3), "A_left": (0, 2), "A_right": (1, 3)}


def recode(rec):
    """Recover a rightward margin by reading each arm in stored time order."""
    z = np.asarray(rec["logits"], dtype=float)
    check(rec["keys"] == ORDER and z.shape == (8, 2) and np.isfinite(z).all(), "AB stream")
    delta, aligned = [], []
    for arm in (0, 1):
        values = [float(b-a) for a, b in z[arm::2]]
        delta.append([values[:2], values[2:]])
        aligned.append([values[0], -values[1], values[2], -values[3]])
    return delta, aligned


def choices(values, ids=range(4)):
    return [signed(float(sum(v[j] for j in ids)/len(ids))) for v in values]


def tally(p, y):
    a, b = p.T
    gain = int(((a == y) & (b != y)).sum())
    harm = int(((b == y) & (a != y)).sum())
    return dict(n=len(y), correct=int((a == y).sum()), reference=int((b == y).sum()),
                gain=gain, harm=harm, net=gain-harm, changes=int((a != b).sum()),
                ties=(p == 0).sum(0).tolist())


def breakdown(cells, y):
    """Four-way partitions are predictive diagnostics, never selection rules."""
    check(cells.shape == (len(y), 2, 4) and len(y) and np.isfinite(cells).all()
          and np.isin(y, (-1, 1)).all(), "paired data")
    p = np.array([choices(v) for v in cells])
    stable = (cells.min(2) > 1e-12) | (cells.max(2) < -1e-12)

    def split(mask):
        a, b = mask.T
        return {k:tally(p[m], y[m]) for k, m in
                (("both", a & b), ("X_only", a & ~b), ("M_only", ~a & b), ("neither", ~a & ~b))}

    groups = split(stable)
    ties = split(p == 0)
    s = groups["both"]["changes"]
    return dict(stable=groups, ties=ties, stable_opposite=s, needed_elsewhere=max(0, 31-s),
                net_both_answered=ties["neither"]["net"])


def bounds(mean, y):
    out = {}
    for e in (.125, .25, .5, 1.):
        limits, uncertain = [], []
        for v in mean.T:
            limits.append([sum(signed(float(a+s*d*2*e)) == int(d) for a, d in zip(v, y))
                           for s in (-1, 1)])
            uncertain.append(int((abs(v) <= 2*e+1e-12).sum()))
        (lo, hi), (ref_lo, ref_hi) = limits
        out[str(e)] = dict(net=[lo-ref_hi, hi-ref_lo], uncertain=uncertain)
    return out


def audit_stream(prep, gpu, rows, stats):
    ready, wire = prep/"ready", prep/"wire"
    check(digest(ready/"seal.json") == PREP and digest(wire/"seal.json") == WIRE, "request pins")
    manifest(ready, ("tasks.json", "summary.json"))
    manifest(wire, ("ids.json", "controls.json"))
    ids = load(wire/"ids.json")
    tasks = {t["j"]:dict(t, ids=ids[str(t["j"])]) for t in load(ready/"tasks.json")}
    pilot = [j for j in sample(rows) if rows[j]["xy"]]
    check(list(tasks) == [j for j, r in enumerate(rows) if r["xy"]]
          and len(tasks) == 435 and len(pilot) == 7, "task support")
    dec = manifest(gpu/"decoded", ("decisions.json", "cost.json"))
    check(stats["decode"] == digest(gpu/"decoded/seal.json") and dec["mq91"] == PREV
          and dec["ready"] == PREP and stats["plan"] == dec["plan"] == PLAN, "decode")
    cost = load(gpu/"decoded/cost.json")
    check(stats["cost"] == cost, "cost")
    previous, current, tests = {}, {}, []
    pin = dec["capture"]
    for tag, indices, dest in (("capture", list(tasks), current), ("pilot", pilot, previous)):
        folder = gpu/"raw"/tag
        check(digest(folder/"seal.json") == pin, "link")
        info = manifest(folder, ("raw.jsonl",))
        pin = info["pilot"]
        check(info["model"] == REV and info["mode"] == tag and info["plan"] == PLAN
              and info["prepared"] == PREP and info["seed"] == SEED, "capture source")
        m = info["metrics"]
        batches = tiles = tokens = 0
        for i, (j, rec) in enumerate(zip(indices, read(folder/"raw.jsonl"), strict=True)):
            t = tasks[j]
            check(rec["i"] == rows[j]["i"] and rec["task"] == t, "ledger")
            recode(rec)
            check(rec["batches"] == 1+int(t["length"] > 2048), "batch size")
            batches += rec["batches"]
            tokens += t["length"]*8
            tiles += t["tiles"]*2
            dest[j] = rec
            slots = [2*(i % 4), 2*(i % 4)+1] if tag == "pilot" else []
            for d, at in zip(rec["checks"], slots, strict=True):
                a, b = rec["logits"][at]
                x, z = d["native_ab"]
                check(at == d["at"] and 0 <= d["single"] <= .25
                      and max(abs(x-a), abs(z-b)) <= d["batch"] <= 1
                      and d["sign_changed"] == (np.sign(a-b) != np.sign(x-z)), "native")
                tests.append(d)
        n = len(indices)
        check(m == cost[tag] and (m["inputs"], m["batches"], m["views"], m["tiles"], m["tokens"])
              == (n*8, batches, n*2, tiles, tokens), "budget")
    drift = max(abs(np.subtract(previous[j]["logits"], current[j]["logits"])).max() for j in pilot)
    check(pin is None and drift == cost["capture"]["pilot_max"] <= .25
          and len(tests) == cost["native_comparisons"] == 14
          and cost["sign_changes"] == sum(t["sign_changed"] for t in tests)
          and cost["native_max"] == {k:max(t[k] for t in tests) for k in ("single", "batch")},
          "pilot replication")
    return current


def panels(rows, pred, views, y, stats):
    def compare(values, ids, field="linked"):
        p = [values[i] for i in ids]
        result = comparison(p, [y[i] for i in ids], [rows[i][field] for i in ids], 0, 1)
        return dict(result, changes=sum(a != b for a, b in p),
                    reference_ties=sum(b == 0 for _, b in p))

    full = list(range(len(rows)))
    primary = compare(pred, full)
    groups = {"source":compare(pred, full, "group")}
    masks = dict(pair=lambda r: bool(r["xy"]), h_positive=lambda r: r["h"] > 0,
                 h_negative=lambda r: r["h"] < 0)
    for k in ("hand", "leg", "foot"):
        masks[k] = lambda r, part=k: r["part"] == part
    for k, keep in masks.items():
        groups[k] = compare(pred, [i for i in full if keep(rows[i])])
    checks = {k:compare(v, full) for k, v in views.items()}
    check(primary == stats["primary"] and groups == stats["groups"] and checks == stats["views"]
          and stats["seed"] == SEED and stats["draws"] == 10000, "12 paired intervals")
    check(primary["groups"] == 176 and groups["source"]["groups"] == 484
          and primary["changes"] == stats["cost"]["changed"], "groups or changes")
    criteria = dict(effect=primary["net"] >= 31, interval=primary["lower_positive"],
                    leave_group=primary["min_drop_net"] >= 1,
                    paint=min(checks[k]["net"] for k in ("red_first", "blue_first")) >= 1,
                    orientation=min(checks[k]["net"] for k in ("A_left", "A_right")) >= 1)
    check(stats["gate"] == dict(criteria=criteria, retain_for_identification=all(criteria.values())),
          "gate")


def run(root, base, prep, gpu, out):
    reports = Path(__file__).resolve().parents[1]/"reports/mq99_decode"
    check(not out.exists() and digest(reports/"recount_plan.md") == SPEC
          and digest(reports/"protocol.md") == PLAN, "audit or destination")
    inputs, dec = root/"inputs", root/"decode"
    cap = Path((root/"train.path").read_text().strip())/"data"
    check(digest(cap/"seal.json") == RAW and digest(dec/"seal.json") == PREV
          and digest(base/"plan/seal.json") == load(inputs/"seal.json")["sources"]["mq16"], "MQ91")
    metrics = verify_seals(inputs, cap, dec)
    rows = load(inputs/"rows.json")
    old, _, costs = verify_log(rows, cap, dec, metrics)
    stats = load(gpu/"summary.json")
    current = audit_stream(prep, gpu, rows, stats)
    pred, cells, views = [], [], {k:[] for k in VIEWS}
    fallback = 0
    saved = load(gpu/"decoded/decisions.json")
    for j, (r, d) in enumerate(zip(rows, saved, strict=True)):
        if r["xy"]:
            delta, v = recode(current[j])
            vote = choices(v)
            check(delta == d["delta"] and np.array_equal(np.reshape(d["margin"], (2, 4)), v),
                  "four cells")
            cells.append(v)
        else:
            vote = [old[j]["D"]]*2
            fallback += sum(costs[j]["D"])
            check(set(d) == {"i", "vote"}, "shared D")
        check(d["i"] == r["i"] and d["vote"] == vote, "vote or identity")
        pred.append(vote)
        for k, ids in VIEWS.items():
            views[k].append(choices(v, ids) if r["xy"] else vote)
    cost = stats["cost"]
    check(cost["fallback_inputs"] == 348 and fallback == cost["fallback_tokens"] == 510462,
          "fallback costs")

    meta = plan(base)
    verify_design(meta, rows, load(inputs/"coverage.json"))
    answers = labels(meta[1], ("hand",)) + labels(meta[1], LOWER)
    y = [int(answers[r["i"]]) for r in rows]
    check(len(y) == 609 and set(y) == {-1, 1}, "train")
    panels(rows, pred, views, y, stats)
    pair = np.array([y[j] for j in current])
    arr = np.asarray(cells)
    check(bounds(arr.mean(2), pair) == stats["sensitivity"], "logit bounds")
    info = breakdown(arr, pair)
    history = {}
    for name, key, total in (("D", "D", 316), ("E", "EQ", 414)):
        ref = np.array([z[key] for z in old])
        check(int((ref == y).sum()) == total, "historical baseline")
        tokens = sum(sum(c.get(key, c["D"])) for c in costs)
        history[name] = dict(inputs=1218, tokens=tokens, correct=total,
                             contrasts={k:tally(np.column_stack([v, ref]), np.array(y))
                                        for k, v in zip(("X", "M"), zip(*pred))})
    dump(out, dict(verified=True, spec=SPEC, score=digest(gpu/"summary.json"),
                   paired_intervals=12, decisions=len(pred)*2, history=history,
                   per_arm=dict(inputs=2088, tokens=cost["capture"]["tokens"]//2+fallback), **info))
    print(out, digest(out), "verified", len(pred), "pairs", info)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
