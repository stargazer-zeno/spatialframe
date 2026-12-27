"""Paired query, frame, group and participant counts for the MQ89 replays.

Called by mq89_score and mq89_replay. Each unit has a fixed participant set.
"""
from collections import Counter
import numpy as np

from mq75_data import require, SEED
from mq89_geometry import decision


def answers(obs, names):
    require(len(obs["values"]) == len(names), "arm count")
    return {k: decision(obs["den"], v, obs["fallback"]) for k, v in zip(names, obs["values"])}


def units(rows, predictions, groups):
    people, folds, by_unit = [], [], []
    for group in groups:
        people.append(frozenset(rows[i]["person"] for i, _ in group))
        f = {rows[i]["fold"] for i, _ in group}
        require(len(f) == 1, "cross-fold comparison")
        folds.append(f.pop())
        votes = [predictions[i, j] for i, j in group]
        require(all(d.keys() == votes[0].keys() for d in votes), "arms differ")
        by_unit.append({k: all(predictions[i, j][k] == rows[i]["gold"][j] for i, j in group)
                        for k in votes[0]})
    return people, folds, by_unit


def clusters(people):
    rest, blocks = set(range(len(people))), []
    while rest:
        group = {rest.pop()}
        while True:
            names = set.union(*(set(people[i]) for i in group))
            near = {i for i in rest if names & people[i]}
            if not near:
                break
            rest.difference_update(near)
            group.update(near)
        blocks.append(sorted(group))
    return blocks


def bootstrap(size, totals):
    """Micro-rate percentile interval with participant blocks, no refitting."""
    n = len(size)
    require(len(totals) == n and n > 1 and min(size) > 0, "participants")
    draw = np.random.default_rng(SEED).integers(0, n, (10000, n))
    rates = 100*np.asarray(totals)[draw].sum(axis=1)/np.asarray(size)[draw].sum(axis=1)
    return np.percentile(rates, [2.5, 97.5]).tolist()


def compare(rows, pred, groups, contrasts, *, boot=False, connected=False):
    if not groups:
        return {"n": 0}
    people, folds, by_unit = units(rows, pred, groups)
    keys = sorted(set.union(*(set(s) for s in people)))
    incidence = np.array([[p in s for s in people] for p in keys], dtype=int)
    weights = incidence.sum(axis=1)
    outcomes = {k: np.array([int(g[k]) for g in by_unit]) for k in by_unit[0]}
    totals = {k: int(v.sum()) for k, v in outcomes.items()}
    blocks = clusters(people) if connected else []
    changes = {}
    for a, b in contrasts:
        d = outcomes[a] - outcomes[b]
        per = incidence @ d
        delta = int(d.sum())
        record = dict(gain=int((d > 0).sum()), harm=int((d < 0).sum()), net=delta,
                      omit=[int(delta-per.max()), int(delta-per.min())],
                      folds=[int(d[np.asarray(folds) == k].sum()) for k in range(4)])
        if connected:
            record["omit_component"] = sorted(int(delta-d[g].sum()) for g in blocks)
        if np.all(incidence.sum(axis=0) == 1):
            record.update(macro_pp=float(np.mean(per/weights)*100),
                          participants=[int((per > 0).sum()), int((per < 0).sum()), int((per == 0).sum())])
            if boot:
                record["ci"] = bootstrap(weights, per)
                record["micro_pp"] = delta/len(groups)*100
        changes[a+"-"+b] = record
    return dict(n=len(groups), people=len(keys), hits=totals, changes=changes,
                by_fold=[folds.count(k) for k in range(4)])


def questions(ids, rows):
    return [((i, j),) for i in ids for j in range(len(rows[i]["gold"]))]


def doubles(ids):
    return [((i, 0), (i, 1)) for i in ids]


def quartets(pairs):
    return [((a, 0), (a, 1), (b, 0), (b, 1)) for a, b in pairs]


def first(rows, ids):
    one = {}
    for i in sorted(ids, key=lambda idx: rows[idx]["file"]):
        r = rows[i]
        one.setdefault((r["video"], r["clip"]), i)
    return list(one.values())


def strata(rows, obs, pred, ids, contrasts):
    qq, dd = questions(ids, rows), doubles(ids)
    out = {}
    for name, test in (("single", False), ("multiple", True)):
        for kind, groups in (("query", qq), ("double", dd)):
            group = [g for g in groups if any(obs[i][j]["polygons"] > 1 for i, j in g) == test]
            out[name+"_"+kind] = compare(rows, pred, group, contrasts)
    return out


def counts(obs, ids):
    items = [o for i in ids for o in obs[i]]
    joint = Counter((o["polygons"] > 1, o["components"] > 1) for o in items)
    return dict(polygons_by_components=[[joint[a, b] for b in (False, True)] for a in (False, True)],
                empty=sum(o["components"] == 0 for o in items),
                changed={k: sum(o["values"][a] != o["values"][b] for o in items)
                         for k, a, b in (("P-B", 1, 0), ("R-B", 2, 0), ("C-R", 3, 2),
                                         ("V-C", 4, 3), ("H-V", 5, 4))})
