"""Score frozen single-image policies on strict opposite-answer training pairs.

python -B scripts/mq132_score.py MQ16 MQ121 MQ131 RUN BLIND_SHA NEW_JSON
Outputs totals, fixed and exhaustive pairs, matched controls and coverage.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq8_data import digest
from mq30_stats import match
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq122_score import REPORT
import mq132_select as roster
import mq132_lock as lock
from mq132_stats import equal_by_prompt, estimate, events, matched_null

LAST = "aa3ce3ec9114ff5a9f3ac577d6747b1cd0ed16c4ffb337231fc9dd4033d3489e"
CONTRASTS = ("M-H", "L-H", "M-L", "DW-M", "RE-M", "W-E")
same = np.testing.assert_array_equal


def frozen(root, pin):
    meta = seal(root/"blind", pin)
    info = seal(root/"selected", meta["selected"])
    require(meta["code"] == digest(Path(lock.__file__)) and info["code"] == digest(Path(roster.__file__))
            and info["plan"] == digest(roster.PLAN), "stale prediction or protocol")
    d = array(root/"selected/roster.npz")
    pred = array(root/"blind/votes.npz")
    same(pred.pop("ids"), d["ids"])
    require(np.all(np.diff(d["ids"]) > 0) and len(set(d["sha"])) == len(d["ids"]), "order or repeated image")
    return d, pred


def pairs(d, y, mask):
    ix = np.flatnonzero(mask)
    fixed, all_pairs = match(d["prompt"][ix], y[ix], d["source"][ix])
    return ix[fixed], [ix[edges] for edges in all_pairs]


def tally(pred, edges):
    return {a: {k: v.sum(0).tolist() for k, v in events(p, edges).items()} for a, p in pred.items()}


def core(d, pred, edges):
    q, g = d["prompt"][edges[:, 0]], d["group"][edges[:, 0]]
    same(q, d["prompt"][edges[:, 1]])
    same(g, d["group"][edges[:, 1]])
    require((d["source"][edges[:, 0]] != d["source"][edges[:, 1]]).all(), "same source")
    out = dict(n=len(edges), prompts=len(set(q)), groups=len(set(g)), images=len(np.unique(edges)))
    if not len(edges):
        return out
    out["counts"] = tally(pred, edges)
    return out


def panel(d, pred, edges, detailed):
    row = core(d, pred, edges)
    if not len(edges):
        return row
    q, g = d["prompt"][edges[:, 0]], d["group"][edges[:, 0]]
    _, loc = np.unique(q, return_index=True)
    success = {a: events(v, edges)["both"].astype(int) for a, v in pred.items()}
    row["comparisons"] = {}
    for key in CONTRASTS:
        a, b = key.split("-")
        delta = success[a]-success[b]
        row["comparisons"][key] = dict(gain=(delta == 1).sum(0).tolist(),
            harm=(delta == -1).sum(0).tolist(), net=delta.sum(0).tolist())
        if detailed:
            success[key] = delta
    if detailed:
        row["by_pair"] = {a: estimate(v, g) for a, v in success.items()}
        row["equal_prompt"] = {a: estimate(equal_by_prompt(v, q), g[loc]) for a, v in success.items()}
    return row


def sections(d, pred, edges):
    same_route = d["route"][edges[:, 0]] == d["route"][edges[:, 1]]
    result = dict(all=panel(d, pred, edges, True),
                  parts={p: panel(d, pred, edges[d["part"][edges[:, 0]] == p], True) for p in roster.PARTS},
                  same_route=panel(d, pred, edges[same_route], False),
                  cross_route=panel(d, pred, edges[~same_route], False))
    result["lists"] = {}
    for k in roster.LISTS:
        n = d[k][edges].sum(1)
        result["lists"][k] = {label: core(d, pred, edges[n == j])
                              for j, label in enumerate(("neither", "one", "both"))}
    result["within_route"] = {}
    for k in sorted(set(d["route"])):
        mask = (d["route"][edges] == k).all(1)
        result["within_route"][k] = core(d, pred, edges[mask])
    return result


def singles(y, pred, mask):
    truth = y[mask, None]
    hit = {k: v[mask] == truth for k, v in pred.items()}
    return dict(n=int(mask.sum()), correct={k: a.sum(0).tolist() for k, a in hit.items()},
                unanswered={k: (v[mask] == 0).sum(0).tolist() for k, v in pred.items()},
                net_M={k: (v.sum(0)-hit["M"].sum(0)).tolist() for k, v in hit.items()})


def score(d, pred, y):
    use = np.ones(len(y), bool)
    primary, combos = pairs(d, y, use)
    require(len(primary) > 0 and len(np.unique(primary)) == primary.size, "no disjoint pairs")
    exhaustive = np.concatenate(combos)
    per_item = dict(all=use, **{p: d["part"] == p for p in roster.PARTS})
    for key, ix in (("fixed", primary), ("any", exhaustive)):
        matched = np.isin(np.arange(len(y)), ix)
        per_item[key] = matched
        per_item["outside_"+key] = ~matched
    rematch = {}
    for k in roster.LISTS:
        per_item[k] = d[k]
        ix, sub = pairs(d, y, d[k])
        rematch[k] = dict(fixed=core(d, pred, ix), exhaustive=core(d, pred, np.concatenate(sub) if sub else ix))
    null = {k: [matched_null(v, d["prompt"], primary, combos) for v in z.T] for k, z in pred.items()}
    return dict(seed=SEED, replicates=REPS, models=["q4", "q8"],
                single={k: singles(y, pred, m) for k, m in per_item.items()},
                fixed=sections(d, pred, primary), exhaustive=sections(d, pred, exhaustive),
                rematched=rematch, random=null)


def main(source, history, last, root, pin, out):
    d, pred = frozen(root, pin)
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]) and len(photos) == 609, "training whitelist")
    result = score(d, pred, y)
    old = load(history/"results.json", REPORT)["panels"]["all"]["scores"]
    prior = load(last/"results.json", LAST)["panels"]
    baseline = {k: prior["All"]["within"]["scores"][k] for k in ("M", "H", "E", "W")}
    baseline.update(L=old["L"], DW=prior["D"]["full"]["scores"]["W"], RE=prior["R"]["full"]["scores"]["E"])
    for k in lock.ARMS:
        for field in ("correct", "unanswered"):
            same(result["single"]["all"][field][k], baseline[k][field][:2])
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for k in ("fixed", "exhaustive"):
        r = result[k]["all"]
        print(k, r["n"], r["prompts"], r["groups"], {a: v["both"] for a, v in r["counts"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=4, type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(*args.paths, args.pin, args.out)
