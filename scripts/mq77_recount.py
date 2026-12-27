"""Replay the MQ77 audit from six raw archives. Export aggregate checks and full coverage.

python -B scripts/mq77_recount.py MQ57 MQ58 MQ60 OLD4 OLD8 MID4 MID8 NEW4 NEW8 ROOT NEW_JSON
Uses historical training answers for evaluation. Never modifies a policy or capture.
"""
import argparse
from collections import Counter
import itertools
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import MODELS, SEALS, load, seal
from mq77_policy import require


def scalar(row, kind, j):
    z = row["scores"][j]
    def pool(a, b):
        return max(a, b) + math.log1p(math.exp(-abs(a-b)))
    raw = z[1]-z[0] if kind == "option" else pool(*z[8:10])-pool(*z[6:8])
    return (-1 if j % 2 else 1)*raw


def vote(scores):
    total = sum(scores) / len(scores)
    require(abs(total) > 1e-12, "unexpected tie in paired archive")
    return int(total > 0)


def route_cells(rows, schedule):
    states, cost = [], []
    for r in rows:
        if schedule == "hash":
            last = int(r["sha"][-1], 16)
            i, j = last & 1, int(bool(last & 2))
        else:
            i, j = map(int, schedule)
        a, d = r["a"][i], r["d"][j]
        states.append(2*int((a > 0) != (d > 0)) + int(abs(d) > abs(a)))
        cost.append([sum(r["ta"])+r["td"][j], sum(r["td"])+r["ta"][i]])
    return np.array(states), np.array(cost)


def sample(action, direct, left, name, sha, y, row):
    a = [scalar(action, "color", j) * (-1 if left else 1) for j in range(2)]
    d = [scalar(direct, "option", j) for j in range(2)]
    return dict(a=a, d=d, A=vote(a), D=vote(d), ta=action["tokens"][:2], td=direct["tokens"][:2],
                noun=name, sha=sha, y=y, row=row)


def extract(key, old, mid, new, captures):
    q, a, b = captures
    images = load(old / "blind/views.json")
    prior = load(mid / "score" / (key + ".json"))
    main = load(old / "score" / (key + ".json"))
    held = load(new / "score/records.json")[key]
    photos = load(new / "blind/views.json")
    old_map, new_map = load(mid / "geometry/map.json"), load(new / "pose/map.json")
    small, large, eligible = [], [], []
    for i, m in enumerate(old_map):
        ref, p, v = m["refs"]["R"], prior[i], images[i]
        if ref is None:
            continue
        j, left = ref
        s = sample(a[j], q[i], left, v["name"], v["sha"], p["truth"], i)
        require(s["A"] == p["R"]["answer"] and s["D"] == p["D"]["answer"], "old answers")
        if p["R"]["unique"]:
            small.append(s)
    for i, m in enumerate(new_map):
        ref, p, v = m["action"], held[i], photos[i]
        if m["count"] != 2 or not ref:
            continue
        j, left = ref
        s = sample(b[j], b[m["direct"]], left, v["name"], v["sha"], p["y"], i)
        require(s["A"] == p["pred"]["R"] and s["D"] == p["pred"]["D"], "new answers")
        large.append(s)
        if p["check"] and p["check"]["unique"]:
            eligible.append(s)
    require((len(small), len(eligible), len(large)) == (84, 114, 128), "reference coverage")
    return small, eligible, large, main, images, held, new_map


def action_values(rows, cells, exclude=None):
    values = [0] * 4
    for r, c in zip(rows, cells):
        if r["noun"] != exclude:
            values[c] += int(r["D"] == r["y"]) - int(r["A"] == r["y"])
    return values


def recheck(rows, route, summary, schedule, expected, out):
    state, cost = route_cells(rows, schedule)
    n = len(rows)
    y, a, d = (np.array([r[k] for r in rows]) for k in ("y", "A", "D"))
    with np.load(out, allow_pickle=False) as data:
        require(np.array_equal(2*np.stack([a, d], axis=1)-1, data["answers"])
                and np.array_equal([r["sha"] for r in rows], data["sha"]), "archive order")
    ref = {"A": np.zeros(n, bool), "D": np.ones(n, bool), "conflict": state > 1,
           "margin": state % 2 == 1, **expected}
    with np.load(route, allow_pickle=False) as paths:
        for k, decision in ref.items():
            require(np.array_equal(paths[k], decision), "first observations " + k)
            correct = np.where(decision, d, a) == y
            stats = summary["scores"][k]
            require(int(correct.sum()) == stats["correct"] and stats["logical"] == 3*n and
                    int(cost[np.arange(n), np.asarray(decision, int)].sum()) == stats["tokens"],
                    "answer and cost")
    fixed = max((a == y).sum(), (d == y).sum())
    ceiling = summary["ceilings"]
    best = max(sum(np.where(np.array(mask)[state], d, a) == y)
               for mask in itertools.product((False, True), repeat=4))
    require(ceiling["fixed"] == fixed and ceiling["extra_cell"] == best - fixed and
            ceiling["extra_photo"] == ((d == y) | (a == y)).sum() - fixed, "ceiling")
    return sum(len(v) for v in ref.values())


def supplied(main, images, records, saved):
    checked = 0
    for scope, section in saved.items():
        counts = Counter()
        changes = {c: [] for c in section["contrasts"]}
        for g, im, z in zip(main, images, records, strict=True):
            if scope == "common" and g["pose"] < 0:
                continue
            start = int(im["sha"][-1], 16) % 2
            one = vote([scalar(z, "color", 4+start)])
            center = [(a+b)/2 for a, b in zip(im["obj"][:2], im["obj"][2:])]
            near = int(math.dist(im["points"][1], center) < math.dist(im["points"][0], center))
            pose = g["identity"] if g["pose"] < 0 else g["pose"]
            pairs = dict(keep=(one, g["identity"]), pose=(one, pose),
                         color=(g["action"], g["identity"]), joint=(g["action"], pose),
                         near=(near, pose), box=(g["boxed"], pose))
            for k, (x, h) in pairs.items():
                require(x in (0, 1) and h in (0, 1), "unexpected fallback")
                counts[k, "correct"] += (x ^ h) == g["side"]
                counts[k, "both_correct"] += (x, h) == (g["target"], g["left"])
                counts[k, "cancelled"] += (x != g["target"] and h != g["left"])
                checked += 1
            for c in changes:
                j, k = c.split("_minus_")
                def outcome(name, flip):
                    x, h = pairs[name]
                    return int((x, h) == (g["target"] ^ flip, g["left"] ^ flip))
                changes[c].append([outcome(j, f) - outcome(k, f) for f in (0, 1)])
        for (name, field), value in counts.items():
            require(section["paths"][name][field] == value, "manual channels")
        for k, effects in changes.items():
            feasible = {(0, 0)}
            for a, b in effects:
                feasible = {(spent+cost, total+v) for spent, total in feasible
                            for cost, v in enumerate((a, b)) if spent+cost <= 5}
            values = [v for _, v in feasible]
            require([min(values), max(values)] == section["contrasts"][k]["both_correct"]["bounds"],
                    "coupled perturbations")
    return checked


def full(rows, held, mapping, captures, route):
    from mq77_factor import compare
    pairs = {r["row"]: (r, decision) for r, decision in zip(rows, route, strict=True)}
    y = np.array([p["y"] for p in held])
    noun = np.array([p["name"] for p in held])
    results, contrasts = {}, {}
    for name in ("D", "W", "R", "A"):
        guess = np.array([p["pred"][name] for p in held])
        cost = 0
        for p, m in zip(held, mapping):
            if p["cost"][name] == 0:
                continue
            index = m["direct"]
            if (name == "W" or (name != "D" and m["count"] == 2)) and m["action"]:
                index = m["action"][0]
            cost += sum(captures[index]["tokens"])
        correct = guess == y
        calls = sum(p["cost"][name] for p in held)
        results[name] = dict(correct=int(correct.sum()), logical=calls, tokens=cost)
        if name not in ("R", "A"):
            continue
        spend = calls
        for i, (r, to_direct) in pairs.items():
            require(guess[i] == r["A"], "base answer")
            guess[i] = r["D"] if to_direct else r["A"]
            spend += 1
            j = int(r["sha"][-1], 16)
            cost += (sum(r["td"]) - r["ta"][1-j%2] if to_direct else r["td"][(j//2)%2])
        results[name + "_route"] = dict(correct=int((guess == y).sum()), logical=spend, tokens=int(cost))
        contrasts[name] = compare(guess == y, correct, noun)
    return dict(n=len(y), eligible=len(rows), nouns=len(set(noun)), methods=results, contrasts=contrasts)


def shared(rows, decisions):
    q, t = rows
    require([r["sha"] for r in q] == [r["sha"] for r in t] and
            [r["y"] for r in q] == [r["y"] for r in t], "cross-backbone identity")
    wins = np.array([[[r[k] == r["y"] for k in ("A", "D")] for r in panel] for panel in rows])
    any_model = wins.any(axis=(0, 2))
    summary = dict(n=len(q), all_wrong=int((~any_model).sum()), models={})
    for j, key in enumerate(MODELS):
        a, d = wins[j].T
        route = np.asarray(decisions[j])
        require(a.sum() >= d.sum(), "A is not the stronger fixed policy")
        grouped = ~a & ~d
        summary["models"][key] = dict(both_wrong=int(grouped.sum()),
            available_only_elsewhere=int((grouped & any_model).sum()),
            corrected=int((~a & d & route).sum()), hurt=int((a & ~d & route).sum()))
    return summary


def audit(old, mid, new, captures, root, output):
    result = root / "results"
    meta = load(result / "seal.json")
    for name, pin in meta["files"].items():
        require(digest(result / name) == pin, "scores")
    seal(root / "routes", meta["routes"])
    seal(root / "data", meta["data"])
    report = load(result / "summary.json")
    factors = load(result / "factors.json")
    require(report["estimated"], "requires a passed source gate")
    blocks = [seal(p / "score", pin) for p, pin in zip((old, mid, new), SEALS)]
    lookup, panels, original = {}, {}, {}
    for m, key in enumerate(MODELS):
        records = []
        for i, pin in enumerate(blocks):
            folder = captures[2*i+m]
            tag = pin["captures" if i == 2 else "source"][key]
            header = load(folder / "seal.json", tag)
            require(digest(folder / "scores.jsonl") == header["files"]["scores.jsonl"], "run")
            records.append(read(folder / "scores.jsonl"))
        parts = extract(key, old, mid, new, records)
        panels[key] = parts
        original[key] = supplied(parts[3], parts[4], records[0], factors[key])
        for name in report["automatic"][key]["source"]["runs"]:
            lookup[key, name] = action_values(parts[0], route_cells(parts[0], name)[0])
    full_panel, strategies = {}, []
    checked = 0
    for key, other in (MODELS, MODELS[::-1]):
        small, new_subset, all_pairs, _, _, held, mapping = panels[key]
        for name in report["automatic"][key]["source"]["runs"]:
            old_c = route_cells(small, name)[0]
            new_c = route_cells(new_subset, name)[0]
            loo = [action_values(small, old_c, r["noun"])[c] > 0 for r, c in zip(small, old_c)]
            same = np.array(lookup[key, name])[new_c] > 0
            cross = np.array(lookup[other, name])[new_c] > 0
            for j, (tag, rows, opt) in enumerate((("source", small, dict(own=loo)),
                                                  ("transfer", new_subset, dict(own=same, cross=cross)))):
                checked += recheck(rows, root / "routes" / f"{key}_{j}_{name}.npz",
                    report["automatic"][key][tag]["runs"][name], name, opt,
                    root / "data" / f"{key}_{j}_out.npz")
        policy = np.array(lookup[key, "hash"])[route_cells(all_pairs, "hash")[0]] > 0
        strategies.append(policy)
        b = read(captures[4 + MODELS.index(key)] / "scores.jsonl")
        full_panel[key] = full(all_pairs, held, mapping, b, policy)
        print(key, full_panel[key])
    overlap = shared([panels[k][2] for k in MODELS], strategies)
    print("Checked", checked, "allocated decisions", original, overlap)
    dump(output, dict(checked_routes=checked, checked_paths=original,
                      full=full_panel, automatic=overlap))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "mid", "new"):
        parser.add_argument(k, type=Path)
    parser.add_argument("captures", nargs=6, type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    audit(**vars(parser.parse_args()))
