"""Audit MQ138 by composing the pre-existing archives, without calling dispatch.

python -B scripts/mq138_audit.py MQ16 MQ121 MQ122 MQ124 MQ134 MQ136 MQ137 RUN PIN RESULT SHA NEW
Check decisions, call costs, training metrics, exact tails and original question pairs.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require
from mq101_audit import answers
from mq123_frozen import TABLE
from mq132_audit import reconstruct
from mq138_lock import REF, FIELDS
from mq138_select import prior_rows
from mq138_score import sealed

same = np.testing.assert_array_equal


def compose(d, ref, obs, previous, z, t, arm):
    """A second implementation using stored support masks and original responses."""
    mode = {"Max": "A", "Consensus": "C"}.get(arm, "S")
    original = ref["h"] != 0
    fallback = np.where(original, "original", "direct")
    route = d["route"].astype("U12")
    vote = np.where((obs["M"] != 0)[:, None], obs["M"][:, None], ref["KV_vote"])
    scan = d["eligible"] & (route != "single") & (arm != "no_restored")
    crop = scan & (d["index"] > 0)
    depth = np.array([r["use"]["depth"] for r in previous])
    other = np.zeros(len(d["ids"]), int)
    if arm in ("D", "L", "X"):
        vote = ref[("A" if arm == "X" else arm)+"_vote"]
        route = np.full_like(route, "direct") if arm == "D" else fallback
        scan[:], crop[:], depth[:] = False, False, 0
    else:
        if arm != "M":
            loc = d["eligible"] & d["allowed"] & (arm != "no_G")
            pol = z["direction"] & (z["pol"] != 0)
            scan |= loc | pol
            crop |= (loc | (pol & (arm != "no_E"))) & (d["index"] > 0)
            if arm != "no_S":
                other = t["ask_"+mode].sum(1)
            require(not (crop & (other > 0)).any(), "double charge")
            proj = z["pol"]*np.where(z["mapping"] == 0, z["height"], z["low"])
            for kind, votes in (("local", loc*d["vote"]), ("projection", proj*(arm != "no_E")),
                                ("supplement", t[mode]*(arm != "no_S"))):
                use = votes != 0
                route[use] = kind
                vote[use] = votes[use, None]
        if arm.startswith("no_"):
            use = route == arm[3:]
            route[use] = fallback[use]
            vote[use] = ref["A_vote"][use]
            if arm == "no_depth":
                depth[:] = 0
        if arm == "Anonymous":
            paid = (route == "original") | (route == "restored")
            vote[paid, 2] = ref["VL_vote"][paid]
    tools = np.column_stack([np.full(len(route), int(arm != "D")), depth, scan,
                             scan*d["categories"], crop.astype(int)+other])
    return vote, route, tools


def account(arm, d, ref, prices, route, tools):
    tokens = np.zeros((len(route), 6), int)
    for i, k in enumerate(route):
        if k not in ("direct", "restored", "original"):
            continue
        kind = "D" if k == "direct" else "L" if arm in ("L", "Anonymous") else "A"
        if k == "restored":
            kind = "VL" if arm == "Anonymous" else "KV"
        q = prices[d["ids"][i]]["costs"][k]
        tiles = int(ref["tiles"][i])
        tokens[i] = [2, sum(q["q4"]), sum(q["q8"]), ref[kind+"_cost"][i],
                     2*tiles, tiles if k == "direct" else 2*tiles]
    return np.column_stack([tokens, tools])


def coefficient_tail(change, groups):
    """Binomial polynomial over group magnitudes rather than signed sums."""
    weights = [abs(int(change[groups == g].sum())) for g in set(groups)]
    poly = [1]
    for w in filter(bool, weights):
        poly = [a+b for a, b in zip(poly+[0]*w, [0]*w+poly)]
    limit = abs(int(change.sum()))
    return sum(n for i, n in enumerate(poly) if abs(2*i-len(poly)+1) >= limit)/sum(poly)


def compare(panel, hits, groups):
    require(panel["n"] == len(groups) and panel["groups"] == len(set(groups)), "denominator")
    start = hits["Full"]
    for k, value in hits.items():
        ref = panel["scores"][k]
        same(ref["correct"], value.sum(0))
        same(ref["none"], (~value.any(1)).sum())
        same(ref["all"], value.all(1).sum())
        if k == "Full":
            continue
        row = panel["versus"][k]
        same(row["net"], start.sum(0)-value.sum(0))
        same(row["gain"], (start & ~value).sum(0))
        same(row["harm"], (~start & value).sum(0))
        same(row["fixed_misses"], (start.any(1) & ~value.any(1)).sum())
        same(row["new_misses"], (value.any(1) & ~start.any(1)).sum())
        if "p" in row:
            same(row["p"], [coefficient_tail(v, groups) for v in (start.astype(int)-value).T])


def adjusted(table):
    for primary in (True, False):
        items = sorted((p, k, j) for k, row in table.items() if (k == "M") == primary
                       for j, p in enumerate(row["p"]))
        high = 0
        for i, (p, k, j) in enumerate(items):
            high = max(high, min(1, p*(len(items)-i)))
            same(high, table[k]["holm"][j])


def main(source, prior, base, measures, local, direction, people, root, pin, result, sha, out):
    report = load(result, sha)
    roster, rows, pred = sealed(root, pin)
    d, original, public, idx, expected, t = prior_rows(source, base, measures, local, direction, people)
    for key in roster:
        same(roster[key], d[key])
    z = array(direction/"selected/observations.npz")
    seal(prior/"blind", REF)
    old = array(prior/"blind/decisions.npz")
    obs = array(measures/"selected/measures.npz")
    for data in (old, obs):
        ix = np.argsort(data["ids"])
        for k in data:
            data[k] = data[k][ix]
        for key in ("ids", "sha", "part", "group"):
            same(data[key], d[key])
    prices = {r["i"]: r for r in load(base/"tokenwork/table.json", TABLE)["rows"]}
    fees = array(root/"blind/costs.npz")
    replay = {}
    costs = load(root/"blind/budget.json")
    all_rows = d["ids"] >= 0
    where = dict(all=all_rows, **{k: d["part"] == k for k in ("hand", "foot", "leg")})
    for k in pred:
        values, route, tools = compose(d, old, obs, original, z, t, k)
        same(route, [r["kind"] for r in rows[k]])
        same(values, pred[k])
        replay[k] = values
        charges = account(k, d, old, prices, route, tools)
        same(charges, fees[k])
        for key, mask in where.items():
            same([costs[key][k][col] for col in FIELDS], charges[mask].sum(0))
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]), "image set")
    hit = {k: v == y[:, None] for k, v in replay.items()}
    for key, m in where.items():
        panel = report["single"][key]
        compare(panel, {k: v[m] for k, v in hit.items()}, d["group"][m])
        for k, v in replay.items():
            rec = panel["scores"][k]
            same(rec["unanswered"], (v[m] == 0).sum(0))
            same(rec["explicit_wrong"], ((~hit[k][m]) & (v[m] != 0)).all(1).sum())
            macro = sum(50*hit[k][m & (y == s)].mean(0) for s in (-1, 1))
            np.testing.assert_allclose(rec["macro"], macro, atol=.000051, rtol=0)
    adjusted(report["single"]["all"]["versus"])
    strings = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    blocks = reconstruct(strings, [idx[i]["group"] for i in d["ids"]], y, all_rows)
    left, right = np.array([p for block in blocks for p in block[1]]).T
    compare(report["fixed"], {k: v[left] & v[right] for k, v in hit.items()}, d["group"][left])
    for k, v in replay.items():
        summary = report["fixed"]["scores"][k]
        valid = (v[left]*v[right]) != 0
        same(summary["unanswered"], (~valid).sum(0))
        same(summary["repeated"], (valid & (v[left] == v[right])).sum(0))
        same(summary["reversed"], ((v[left] == 1) & (v[right] == -1)).sum(0))
    changed = np.any(replay["Full"] != replay["M"], axis=1)
    active = np.logical_or.reduce([v != 0 for v in expected.values()])
    require(not (changed & ~active).any(), "unplanned intervention")
    same(sum((replay["Full"] != replay["no_"+k]).astype(int) for k in "GES"),
         (replay["Full"] != replay["M"]).astype(int))
    misses = {}
    for k in ("M", "X", "L"):
        start, end = hit[k].any(1), hit["Full"].any(1)
        def split(mask):
            return dict(Counter(rows["Full"][i]["kind"] for i in np.flatnonzero(mask)))
        misses[k] = dict(new=split(start & ~end), repaired=split(~start & end))
    audit = dict(arms=len(pred), checked_votes=len(pred)*len(y)*3, checked_costs=len(pred)*len(y),
                 pairs=len(left), exact_tests=3*(len(pred)-1), active=int(active.sum()),
                 groups=len(set(d["group"][active])), changed_images=int(changed.sum()),
                 shared_failures=misses, outside_changes=0)
    dump(out, audit)
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "prior", "base", "measures", "local", "direction", "people", "root",
              "pin", "result", "sha", "out"):
        cli.add_argument(k, type=str if k in ("pin", "sha") else Path)
    main(**vars(cli.parse_args()))
