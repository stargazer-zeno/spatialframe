"""Score MQ125 frozen VISOR paths and resolve hand-only reward ties.

python -B scripts/mq125_score.py RUN PIN MQ109 MQ106 MQ88 MQ105 NEW_JSON
Only aggregate counts leave the scoring process. Oracle actions are not policies.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import PAIR, REGISTRY
from mq107_detect import INPUT
from mq107_score import match, convert
from mq108_check import object_ok
from mq125_inputs import LIMIT, MODES, PLAN
from mq125_opt import optimize, pair
import mq125_returns as receiver

REPORT = "8d696d7c9296b04b87d7fa3e29d6808846cad62af0145dfe3ca8a88c7bf95118"
PATHS = tuple(k+a for k in MODES for a in receiver.ARMS)
RAW = tuple(k+a for k in MODES for a in "BS")


def outcome(r, obs, box, hands, label):
    mapping, _ = match(r["regions"]["same"], hands)
    result = {}
    for key in PATHS:
        rank = r["plans"][key[0]]["rank"]
        target = r["boxes"][rank] if rank is not None else None
        fee, slot = obs["actions"][key]
        obj = int(object_ok(target, box))
        hand = int(convert({"selected": slot}, mapping)["selected"] == label)
        result[key] = (fee, hand, obj*hand, obj, slot)
    return result


def frames(run, pin, previous, old, registry, pairing):
    meta = seal(run/"blind", pin)
    selected = seal(run/"selected", meta["selected"])
    require(meta["code"] == digest(Path(receiver.__file__)) and selected["protocol"] == digest(PLAN)
            and selected["code"] == digest(Path(receiver.inputs.__file__)), "lock")
    prior = load(previous/"results.json", REPORT)
    require(meta["reference"] == prior["seal"], "reference")
    routes = load(run/"selected/routes.json")
    actions = load(run/"blind/actions.json")
    budget = load(run/"blind/budget.json")
    seal(old/"visor", INPUT)
    refs, links = [load(old/"visor"/name) for name in ("prompts.json", "join.json")]
    source = load(registry/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, a)) for a in load(pairing/"contact/pairs.json", PAIR)]
    keys = [q for g in pairs for q in g]
    require(len(pairs) == 397 and all(len(g) == 2 for g in pairs) and len(set(keys)) == 794, "support")
    people = {q: source[q[0]]["person"] for q in keys}
    require(len(set(people.values())) == 23 and all(people[a] == people[b] for a, b in pairs), "people")
    data = {}
    for r, v, target, link in zip(routes, actions, refs, links, strict=True):
        i, j = q = link["i"], link["j"]
        require(q in people and q not in data and r["sha"] == v["sha"] == target["sha"], "binding")
        label = source[i]["gold"][j]
        require(label in (-1, 1), "training reference")
        data[q] = outcome(r, v, target["box"], link["hands"], label)
    require(len(data) == 764 and sum(a in data and b in data for a, b in pairs) == 382, "missing frames")
    for q in keys:
        data.setdefault(q, dict.fromkeys(PATHS, (0, 0, 0, 0, 0)))
    return data, pairs, people, budget, prior["results"]


def combine(rows):
    """Score both frames of a pair using a complete action on each frame."""
    c = sum(x[0] for x in rows)
    h, j, o = [int(all(x[t] for x in rows)) for t in (1, 2, 3)]
    return c, h, j, o


def units_for(group, data, modes=MODES, same_slot=False):
    options = []
    for q in group:
        anchor = data[q]["PT"]
        choices = {data[q][k][:3] for k in RAW if k[0] in modes and
                   (not same_slot or (data[q][k][0], data[q][k][4]) == (anchor[0], anchor[4]))}
        require(bool(choices), "missing complete action")
        options.append(choices)
    return options[0] if len(options) == 1 else pair(*options)


def fixed(groups, data, budget):
    result = {}
    for k in PATHS:
        values = [combine([data[q][k] for q in group]) for group in groups]
        c, h, j, o = map(sum, zip(*values, strict=True))
        require(c == budget["costs"][k] and (c <= LIMIT) == (k in budget["feasible"]), "cost")
        result[k] = dict(cost=c, hand=h, joint=j, target=o, hidden=h-j, eligible=c <= LIMIT)
    return result


def concentration(groups, people, active):
    count = Counter(people[g[0]] for g, flag in zip(groups, active, strict=True) if flag)
    per = [count[p] for p in set(people.values())]
    n = sum(per)
    return dict(n=n, participants=len(count), largest=max(per), leave_one=[n-max(per), n-min(per)],
                top3=sum(sorted(per, reverse=True)[:3]))


def analyze(groups, data, people, budget, old):
    baseline = fixed(groups, data, budget)
    for k in MODES:
        for arm, metric, field in (("S", "object", "target"), ("S", "hand", "hand"),
                                   ("S", "both", "joint"), ("T", "T", "joint"), ("B", "B", "joint")):
            require(baseline[k+arm][field] == old[metric]["hits"][k], "historical counts")
    best = {}
    for metric in ("hand", "joint"):
        top = max(v[metric] for v in baseline.values() if v["eligible"])
        best[metric] = dict(hits=top, methods=[k for k, v in baseline.items() if v["eligible"]
                                             and v[metric] == top])
    options = [units_for(g, data) for g in groups]
    bounds = optimize(options, LIMIT)
    def has(u, j):
        return any(h and hit == j for _, h, hit in u)
    potential = [has(u, 1) for u in options]
    hand_only = [has(u, 0) for u in options]
    ties = [a and b for a, b in zip(potential, hand_only, strict=True)]
    anchor = [combine([data[q]["PT"] for q in g]) for g in groups]
    same = [units_for(g, data, same_slot=True) for g in groups]
    for flags, (_, h, j, _) in zip(same, anchor, strict=True):
        require(all(v[1] == h for v in flags) and any(v[2] == j for v in flags), "hand mismatch")
    def describe(flags):
        return concentration(groups, people, flags)
    restricted = dict(
        lower=sum(min(x[2] for x in u) for u in same),
        upper=sum(max(x[2] for x in u) for u in same),
        improves=describe([not a[2] and has(u, 1) for u, a in zip(same, anchor, strict=True)]),
        risks=describe([bool(a[2]) and has(u, 0) for u, a in zip(same, anchor, strict=True)]))
    events = dict(ambiguous=describe(ties),
                  target_unrecoverable_given_hand=describe([b and not a for a, b in zip(potential, hand_only)]),
                  no_hand_hit=describe([not a and not b for a, b in zip(potential, hand_only)]),
                  must_be_joint_when_hand_hits=describe([a and not b for a, b in zip(potential, hand_only)]),
                  hidden_PT=describe([a[1] and not a[2] for a in anchor]),
                  recoverable_PT=describe([a[1] and not a[2] and z for a, z in zip(anchor, potential)]))
    require(bounds["unlimited"]["width"] == events["ambiguous"]["n"], "tie count")
    return dict(n=len(groups), fixed=baseline, best=best, budgets=bounds, events=events,
                same_slot_cost=restricted,
                oracle_room=bounds["cap"]["extrema"]["j_max"]-best["joint"]["hits"])


def main(run, pin, previous, old, registry, pairing, out):
    data, pairs, people, budget, report = frames(run, pin, previous, old, registry, pairing)
    result = dict(protocol=digest(PLAN), pin=pin, code=digest(Path(__file__)), budget=LIMIT,
                  evidence_verified=False, split="exposed_visor_train")
    for label, groups in (("queries", [(q,) for g in pairs for q in g]), ("pairs", pairs)):
        v = analyze(groups, data, people, budget, {k: r[label] for k, r in report.items()})
        result[label] = v
        print(label, v["best"], v["budgets"]["cap"], v["same_slot_cost"])
    dump(out, result)
    print(digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pin", "previous", "old", "registry", "pairing", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
