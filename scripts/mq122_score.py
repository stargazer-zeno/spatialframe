"""Compare frozen MQ122 outputs to MQ121, then join training labels once.

python -B scripts/mq122_score.py MQ16 MQ121 RUN BLIND_PIN NEW_JSON
Reports simultaneous misses including ties, attribution and concentration.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq30_data import components, plan
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers, paired, SEED, REPS
from mq121_score import summary
import mq122_policy as policy
import mq122_inputs as inputs
import mq122_pack as pack
import mq122_replay as replay

REF = "ee6989a7746baa5d787df253691a93de44bd4ea1b8b53c442193d8d3b89e417c"
REPORT = "80318325325d500dcc99270cfc88b57071b005ce85eae1f9a9f45ed2d03c1a41"
ARMS = ("L", "A", "G", "K", "KV")
STEPS = ("L-A", "A-G", "G-K", "K-KV", "L-KV", "A-KV")
same = np.testing.assert_array_equal


def compare(source, old, run, pin):
    blind = seal(run/"blind", pin)
    paid = seal(run/"paid", blind["paid"])
    active = seal(run/"selected", paid["selected"])
    for meta, mod in zip((blind, paid, active), (replay, pack, inputs), strict=True):
        require(meta["code"] == digest(Path(mod.__file__)), "version")
    require(active["protocol"] == digest(inputs.DESIGN)
            and active["policy"] == digest(Path(policy.__file__)), "plan")
    a = array(run/"blind/decisions.npz")
    rows = load(run/"selected/rows.json")
    seal(old/"blind", REF)
    d = array(old/"blind/decisions.npz")
    public, idx, _, parts = plan(source)
    ids = d["ids"]
    same(a["ids"], ids)
    for k in ("i", "part", "sha", "h"):
        same([r[k] for r in rows], d["ids" if k == "i" else k])
    same(parts[ids], d["part"])
    same([public[i]["sha"] for i in ids], d["sha"])
    same(components(public, idx)[ids], d["group"])
    kind = np.array(["direct", "original", "single", "restored"])[d["V"]]
    for k, label in (("rule", "geometry"), ("depth", "depth")):
        kind[d[k] != 0] = label
    same(kind, a["kind"])
    same(kind, [r["kind"] for r in rows])
    same([r["vote"] for r in rows], d["side"]+d["rule"]+d["depth"])
    same([r["order"] for r in rows], np.where(kind == "original", d["h"],
         np.where(kind == "restored", d["alt"], 1)))
    same(a["values"], d["KV_vote"])
    take = np.isin(kind, policy.PAID)
    same(a["costs"][:, 0], d["KV_cost"]*take)
    same(a["costs"][:, 1], d["tiles"]*2*take)
    same(a["costs"][:, 2], d["tiles"]*(1+(kind != "direct"))*take)
    return d, rows, [public[i]["question"] for i in ids], [idx[i]["group"] for i in ids]


def frequency(items):
    counts = Counter(items)
    return np.array([counts[x] for x in items])


def masks(rows, questions, sources, groups):
    norm = [" ".join(q.lower().split()) for q in questions]
    action = np.array([r["code"] in ("up", "raised_heel") and r["support"] for r in rows])
    depth = np.array([r["code"] == "depth" for r in rows])
    count = Counter(q for q, z in zip(norm, depth, strict=True) if z)
    frequent = depth & np.array([count[q] >= 12 for q in norm])
    repeat = frequency(norm) > 1
    multi = frequency(groups) > 1
    shared = frequency(sources) > 1
    return dict(action=action, depth=frequent, frequent=action | frequent, repeat=repeat,
                shared_source=shared, multi=multi, any_flag=action | frequent | repeat | multi | shared)


def transitions(start, end, y, groups, ci=False):
    a, b = (np.any(v == y[:, None], axis=1) for v in (start, end))
    new, saved = a & ~b, b & ~a
    tally = Counter(groups[new])
    bucket = Counter(groups[saved])
    delta = [tally[g]-bucket[g] for g in set(groups)]
    net = int(new.sum()-saved.sum())
    out = dict(n=len(y), before=int(sum(~a)), after=int(sum(~b)), new=int(sum(new)),
               rescued=int(sum(saved)), net=net, both=int(sum(~a & ~b)),
               groups=len(delta), new_groups=len(tally), max_new=max(tally.values(), default=0),
               net_leave_one=[net-max(delta), net-min(delta)] if len(delta) > 1 else None,
               correct_delta=((end == y[:, None]).sum(0)-(start == y[:, None]).sum(0)).tolist(),
               new_from_hits=[int(sum(new & ((start == y[:, None]).sum(1) == k))) for k in (1, 2, 3)],
               new_explicit=int(sum(new & (end != 0).all(1))))
    if ci:
        val = paired((~a).astype(int), (~b).astype(int), np.ones(len(y), int), groups)
        require(val["net"] == net, "paired count")
        out.update(pp=val["pp"], ci95_pp=val["ci95_pp"])
    return out


def analyze(d, rows, questions, sources, y):
    kind, code = [np.array([r[k] for r in rows]) for k in ("kind", "code")]
    g, p = d["group"], d["part"]
    pred = {k: d[k+"_vote"] for k in ARMS}
    all_rows = np.ones(len(y), bool)
    def delta(mask, step="L-KV", ci=False):
        i, j = step.split("-")
        return transitions(pred[i][mask], pred[j][mask], y[mask], g[mask], ci)
    scores = {k: summary(z, y) for k, z in pred.items()}
    by_route = {}
    for key in policy.FREE+policy.PAID:
        use = kind == key
        by_route[key] = dict(all=delta(use), **{k: delta(use & (p == k)) for k in sorted(set(p[use]))})
    detail = {k: delta((kind == "geometry") & (code == k)) for k in sorted(set(code[kind == "geometry"]))}
    flags = masks(rows, questions, sources, g)
    concentration = {k: dict(inside=delta(v), outside=delta(~v)) for k, v in flags.items()}
    for k in ("geometry", "depth", "single"):
        use = kind == k
        by_route[k]["flagged"] = delta(use & flags["any_flag"])
        by_route[k]["outside"] = delta(use & ~flags["any_flag"])
    changes = {step: delta(all_rows, step, True) for step in STEPS}
    for name in ("new", "rescued", "before", "after"):
        require(sum(r["all"][name] for r in by_route.values()) == changes["L-KV"][name], "partition")
    return dict(scores=scores, changes=changes, routes=by_route, geometry=detail,
                concentration=concentration, seed=SEED, resamples=REPS, evidence_verified=False)


def main(source, old, run, pin, out):
    d, rows, questions, sources = compare(source, old, run, pin)
    before = load(old/"results.json", REPORT)["panels"]["all"]["scores"]
    y, hashes = answers(source, d["ids"])
    require(hashes == set(d["sha"]), "training panel")
    result = analyze(d, rows, questions, sources, y)
    for k, v in result["scores"].items():
        require(v == before[k], "prior agreement")
    result.update(blind=pin, reference=REF, matched=int(d["KV_vote"].size))
    dump(out, result)
    print(result["matched"], result["changes"]["L-KV"], digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old", "run", "pin", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
