"""Score sealed MQ126 decisions and audit where the full proposal pool helps.

python -B scripts/mq126_score.py RUN PIN MQ125 MQ106 MQ88 MQ105 NEW_JSON
Only this stage can consult training references and archived counterfactual S.
The three joint ceilings use different action sets, never policy predictions.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_stats import bootstrap
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_score import match, convert
from mq108_check import object_ok
from mq125_opt import table, endpoint, pair
import mq126_replay as replay
from mq126_routes import PRIOR, LIMIT, MODES

BLIND = "737351042e16e86675d0b619046cff66940f14e41f6b686f307ad25f7f582a8f"
PREVIOUS = "b39bb796eaa21a6ce66566eef762ddcefa3fddfb195ab48ae58b81d52f905174"
LEVELS = ("old", "measured", "optimistic")
METRICS = ("object", "hand", "joint")
STAGES = ("no_target", "unselected", "contact")
REMAINS = ("new_B", "missing_S", "exhausted")


def classify(good, selected, new_joint, hand_possible):
    """Classify a miss after exhausting the old ten paths. Do not impute any S."""
    if not good:
        return "no_target", "exhausted"
    stage = "contact" if good & selected else "unselected"
    if new_joint:
        return stage, "new_B"
    return stage, "missing_S" if good-selected and hand_possible else "exhausted"


def observation(row, pred, obj, link, gold, prior, old):
    mapping, _ = match(row["regions"]["same"], link["hands"])
    require(gold in (-1, 1), "contact label")

    def hit(slot):
        require(slot in (-1, 0, 1), "bad slot")
        return int(convert({"x": slot}, mapping)["x"] == gold)

    good = {j for j, b in enumerate(row["boxes"]) if object_ok(b, obj["box"])}
    flags = {}
    for k in MODES:
        j, slot, _ = pred[k]
        flags[k] = (int(j in good), hit(slot), int(j in good)*hit(slot))
    measured = {}
    for k, p in prior["plans"].items():
        j = p["rank"]
        if j is None:
            continue
        c, v = old["actions"][k+"S"]
        require(c == 1 and old["actions"][k+"B"] == [0, row["B"][j]]
                and measured.setdefault(j, v) == v, "prior action")
    require(sorted(measured) == row["selected"] and old["actions"]["PT"] == [pred["PT"][2], pred["PT"][1]]
            and pred["PT"][0] == prior["plans"]["P"]["rank"], "prior PT")
    old_set = set(measured)
    opts = {k: set() for k in LEVELS}
    for j, v in enumerate(row["B"]):
        b = (0, hit(v), hit(v)*int(j in good))
        if j in measured:
            h = hit(measured[j])
            opts["old"].update([b, (1, h, h*int(j in good))])
        else:
            opts["measured"].add(b)
            possible = int(gold in mapping)
            opts["optimistic"].add((1, possible, possible*int(j in good)))
    if not row["B"]:
        opts["old"].add((0, 0, 0))
    opts["measured"].update(opts["old"])
    opts["optimistic"].update(opts["measured"])
    status = None
    if not any(t[2] for t in opts["old"]):
        stage, remaining = classify(good, old_set, any(t[2] for t in opts["measured"]), gold in mapping)
        status = (stage, remaining)
    p, s, _ = pred["PT"]
    same = any(v == s and j in good for j, v in enumerate(row["B"]))
    return dict(flags=flags, opts=opts, status=status, target=bool(good), hand=gold in mapping,
                same_B=bool(flags["PT"][1] and (p in good or same)), has_missing=bool(good-old_set))


def empty():
    return dict(flags=dict.fromkeys(MODES, (0, 0, 0)), opts={k: {(0, 0, 0)} for k in LEVELS},
                target=False, hand=False, same_B=False, status=("no_target", "exhausted"), has_missing=False)


def collect(run, pin, previous, source, registry, pairing):
    rec = seal(run/"blind", pin)
    route = seal(run/"selected", rec["selected"])
    require(rec["code"] == digest(Path(replay.__file__)) and route["prior"] == PRIOR
            and route["protocol"] == digest(replay.routes.PLAN)
            and route["code"] == digest(Path(replay.routes.__file__)), "version")
    seal(previous/"selected", PRIOR)
    require(seal(previous/"blind", BLIND)["selected"] == PRIOR, "previous")
    seal(source/"visor", INPUT)
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, x)) for x in load(pairing/"contact/pairs.json", PAIR)]
    people = {q: rows[q[0]]["person"] for g in pairs for q in g}
    require(len(pairs) == 397 and len(people) == 794 and len(set(people.values())) == 23
            and all(people[i] == people[j] for i, j in pairs), "support")
    data = {}
    files = [run/"selected/routes.json", run/"blind/outputs.json", source/"visor/prompts.json",
             source/"visor/join.json", previous/"selected/routes.json", previous/"blind/actions.json"]
    for r, z, obj, link, a, b in zip(*map(load, files), strict=True):
        i, j = q = link["i"], link["j"]
        require(q in people and q not in data and r["sha"] == z["sha"] == obj["sha"] == a["sha"] == b["sha"]
                and a["boxes"] == r["boxes"] and a["regions"] == r["regions"], "binding")
        data[q] = observation(r, z, obj, link, rows[i]["gold"][j], a, b)
    require(len(data) == 764 and sum(a in data and b in data for a, b in pairs) == 382, "missing")
    for q in people:
        if q not in data:
            data[q] = empty()
    return pairs, people, data


def paired(a, b, owners, interval):
    delta = np.asarray(b, int)-np.asarray(a, int)
    up, down = int(sum(delta > 0)), int(sum(delta < 0))
    result = dict(gain=up, loss=down, net=up-down)
    if interval:
        masks = np.array([[p == person for p in owners] for person in sorted(set(owners))], int)
        by = masks@delta
        sizes = masks.sum(axis=1)
        result.update(improved=int(sum(by > 0)), harmed=int(sum(by < 0)), changed=int(sum(masks@abs(delta) > 0)),
                      leave_out=[int(sum(by)-max(by)), int(sum(by)-min(by))],
                      ci_pp=bootstrap(sizes.tolist(), by.tolist()))
    return result


def counts(groups, data, owners):
    scores = {}
    for k in MODES:
        scores[k] = {label: [int(all(data[q]["flags"][k][i] for q in g)) for g in groups]
                     for i, label in enumerate(METRICS)}
    hits = {k: {label: sum(vals) for label, vals in m.items()} for k, m in scores.items()}
    changes = {}
    for a, b in [("PT", k) for k in MODES if k != "PT"]+[("W5", "W")]:
        changes[b+"-"+a] = {label: paired(scores[a][label], scores[b][label], owners, label == "joint")
                             for label in METRICS}
    return hits, changes


def ceiling(groups, data, level):
    units = []
    for g in groups:
        options = [data[q]["opts"][level] for q in g]
        units.append(options[0] if len(options) == 1 else pair(*options))
    result = endpoint(table(units), LIMIT)
    high = result["extrema"]["j_max"]
    prices = []
    for u in units:
        fees = [c for c, _, j in u if j]
        if fees:
            prices.append(min(fees))
    require(len(prices) == high and sum(prices) <= LIMIT, "budget is binding")
    return dict(joint=high, minimum_cost=sum(prices), zero_cost=prices.count(0))


def detail(data, people, hand_hit):
    subset = [q for q, r in data.items() if r["status"] and r["flags"]["PT"][1] == hand_hit]
    cell = Counter(data[q]["status"] for q in subset)
    return dict(n=len(subset), participants=len({people[q] for q in subset}),
                missing_valid=sum(data[q]["has_missing"] for q in subset),
                no_hand=sum(not data[q]["hand"] for q in subset),
                cells={s: {a: cell[s, a] for a in REMAINS} for s in STAGES})


def main(run, pin, previous, source, registry, pairing, out):
    pairs, people, data = collect(run, pin, previous, source, registry, pairing)
    old = load(previous/"results.json", PREVIOUS)
    result = dict(protocol=digest(replay.routes.PLAN), pin=pin, previous=PREVIOUS, seed=20261227,
                  code=digest(Path(__file__)), evidence_verified=False, split="exposed_visor_train")
    for name, groups in (("queries", [(q,) for g in pairs for q in g]), ("pairs", pairs)):
        owners = [people[g[0]] for g in groups]
        hits, changes = counts(groups, data, owners)
        levels = {k: ceiling(groups, data, k) for k in LEVELS}
        p = old[name]["fixed"]["PT"]
        require(hits["PT"] == dict(object=p["target"], hand=p["hand"], joint=p["joint"])
                and levels["old"]["joint"] == old[name]["budgets"]["cap"]["extrema"]["j_max"], "previous counts")
        target = sum(all(data[q]["target"] for q in g) for g in groups)
        both = sum(all(data[q]["target"] and data[q]["hand"] for q in g) for g in groups)
        same = sum(all(data[q]["same_B"] for q in g) for g in groups)
        require(levels["optimistic"]["joint"] <= both and same >= max(hits[k]["joint"] for k in
                ("K", "W5", "W", "PT")), "bound")
        result[name] = dict(n=len(groups), hits=hits, changes=changes, ceilings=levels,
                            object_any=target, both_any=both, same_B=same)
        print(name, hits, levels, same)
    result["old_unreachable"] = {k: detail(data, people, i) for i, k in enumerate(("miss", "hit"))}
    require([result["old_unreachable"][k]["n"] for k in ("hit", "miss")] == [108, 372], "population")
    print(result["old_unreachable"])
    dump(out, result)
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pin", "previous", "source", "registry", "pairing", "out"):
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
