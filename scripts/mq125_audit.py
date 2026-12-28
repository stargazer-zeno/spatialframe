"""Recount MQ125 outcomes directly from overlap and verify attainable endpoint costs.

python -B scripts/mq125_audit.py RUN RESULT_PIN MQ106 MQ88 MQ105 NEW_JSON
Use bit sets of costs for each unconstrained optimum. The additional decomposition
of repairable PT errors is descriptive, computed after primary scoring.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from mq8_data import digest, dump
from mq77_inputs import seal, load
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_check import hit
from mq109_check import overlap
from mq125_inputs import MODES, LIMIT
from mq125_returns import ARMS
import mq125_score as scoring


def attainable(prices):
    """Set bit c for every exact cost c attainable by these per-unit choices."""
    bits = 1
    for options in prices:
        updated = 0
        for c in options:
            require(0 <= c <= 2, "bad event cost")
            updated |= bits << c
        bits = updated
    require(bits, "no feasible path")
    return bits


def bounds(options, budget):
    """Prove both independent per-item bounds reachable within and at the budget."""
    max_hand = max_joint = min_joint = 0
    costs = [[], []]
    for variants in options:
        hand = max(h for _, h, _ in variants)
        low = min(j for _, h, j in variants if h == hand)
        high = max(j for _, h, j in variants if h == hand)
        max_hand += hand
        max_joint += high
        min_joint += low
        for k, j in enumerate((low, high)):
            costs[k].append({c for c, h, v in variants if h == hand and v == j})
    cheapest = []
    for prices in costs:
        bits = attainable(prices)
        require(bool((bits >> budget) & 1), "exact budget not certified")
        cheapest.append((bits & -bits).bit_length()-1)
    return dict(h_max=max_hand, j_max=max_joint, h_max_at_j=max_hand,
                j_min_at_h=min_joint, j_max_at_h=max_joint), cheapest


def cartesian(items):
    return {(sum(row[0] for row in action), int(all(row[1] for row in action)),
             int(all(row[2] for row in action))) for action in product(*items)}


def verify_panel(groups, data, report):
    options = []
    same_min = same_max = 0
    for g in groups:
        options.append(cartesian([set(x[:3] for x in data[q].values()) for q in g]))
        restrict = []
        for q in g:
            options_q = data[q]
            c, _, _, slot = options_q["PT"]
            restrict.append({x[:3] for x in options_q.values() if x[0] == c and x[3] == slot})
        vals = [j for _, _, j in cartesian(restrict)]
        same_min += min(vals)
        same_max += max(vals)
    for arm, totals in report["fixed"].items():
        paths = [cartesian([{data[q][arm][:3]} for q in g]).pop() for g in groups]
        actual = tuple(map(sum, zip(*paths, strict=True)))
        require(actual == (totals["cost"], totals["hand"], totals["joint"]), "fixed paths")
    bound, fees = bounds(options, LIMIT)
    for name in ("cap", "unlimited", "exact"):
        ref = report["budgets"][name]
        require(bound == ref["extrema"], "outcome certificate")
        expected = [LIMIT]*2 if name == "exact" else fees
        require([ref["witnesses"][k]["cost"] for k in ("fewest_joint", "most_joint")] == expected,
                "cost certificate")
    same = report["same_slot_cost"]
    require((same_min, same_max) == (same["lower"], same["upper"]), "same slot and cost")
    return dict(min_cost=fees, exact=LIMIT, simultaneous=True, fixed=len(report["fixed"]))


def breakdown(data):
    """For each PT joint miss, is another physically linked path correct?"""
    counts = Counter()
    for row in data.values():
        fee, hand, joint, _ = row["PT"]
        if joint:
            continue
        # Both alternate outputs at the P box vs a new selection at the same per-frame fee.
        same_box = any(row["P"+key][2] for key in "BS")
        same_fee = any(c == fee and j for c, _, j, _ in row.values())
        any_joint = any(x[2] for x in row.values())
        case = ("unreachable" if not any_joint else "either" if same_box and same_fee else
                "same_box_only" if same_box else "same_fee_only" if same_fee else "both_changes")
        counts["hand_hit" if hand else "hand_miss", case] += 1
    return {name: {k: counts[name, k] for k in
            ("unreachable", "either", "same_box_only", "same_fee_only", "both_changes")}
            for name in ("hand_hit", "hand_miss")}


def main(run, pin, old, registry, pairing, out):
    result = load(run/"results.json", pin)
    require(result["code"] == digest(Path(scoring.__file__)), "score version")
    meta = seal(run/"blind", result["pin"])
    seal(run/"selected", meta["selected"])
    seal(old/"visor", INPUT)
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = [list(map(tuple, p)) for p in load(pairing/"contact/pairs.json", PAIR)]
    single = [(q,) for g in pairs for q in g]
    data = {}
    for r, v, obj, link in zip(load(run/"selected/routes.json"), load(run/"blind/actions.json"),
                                load(old/"visor/prompts.json"), load(old/"visor/join.json"), strict=True):
        require(r["sha"] == obj["sha"] == v["sha"], "frames")
        i, j = link["i"], link["j"]
        row = {}
        for key, (cost, slot) in v["actions"].items():
            rank = r["plans"][key[0]]["rank"]
            h = int(bool(slot) and hit(r["regions"]["same"][int(slot == 1)],
                                       link["hands"], rows[i]["gold"][j]))
            correct = int(rank is not None and overlap(r["boxes"][rank], obj["box"]) >= .5)
            row[key] = cost, h, h*correct, slot
        data[i, j] = row
    for q, in single:
        data.setdefault(q, {k+a: (0, 0, 0, 0) for k in MODES for a in ARMS})
    check = {k: verify_panel(g, data, result[k]) for k, g in (("queries", single), ("pairs", pairs))}
    extra = breakdown(data)
    n = sum(v for c in extra.values() for k, v in c.items() if k != "unreachable")
    require(n == result["queries"]["oracle_room"], "headroom")
    dump(out, dict(results=pin, verified=check, post_score_PT_misses=extra))
    print(load(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "pin", "old", "registry", "pairing", "out"):
        p.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(p.parse_args()))
