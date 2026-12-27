"""Verify the matching limits using binary incidence constraints on training clips.

python -B scripts/mq88_check.py DATA AUDIT NEW_JSON
Reuses the private extraction, checks geometry using centers, and regroups
opposing assignments independently of the graph matching implementation.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq75_data import require
from mq88_shapes import SUMMARY


def packing(edges, unit):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix
    links = sorted({tuple(sorted((unit[i], unit[j]))) for i, j in edges if unit[i] != unit[j]})
    if not links:
        return 0
    ids = {n: i for i, n in enumerate(sorted({x for e in links for x in e}))}
    k = len(links)
    a = csc_matrix((np.ones(2*k), ([ids[x] for e in links for x in e],
                                    np.repeat(np.arange(k), 2))), shape=(len(ids), k))
    result = milp(-np.ones(k), integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(a, 0, 1), options={"mip_rel_gap": 0.})
    require(result.success and result.mip_gap < 1e-8 and
            (a @ np.rint(result.x) <= 1).all(), "integer optimum")
    return int(np.rint(result.x).sum())


def components(rows, pairs):
    population = [set(rows[i]["person"] for i in pair) for pair in pairs]
    sizes = []
    rest = set(range(len(pairs)))
    while rest:
        cluster = {rest.pop()}
        while True:
            people = set.union(*(population[i] for i in cluster))
            more = {i for i in rest if people & population[i]}
            if not more:
                break
            cluster.update(more)
            rest.difference_update(more)
        sizes.append(len(cluster))
    counts = Counter(p for pair in population for p in pair)
    groups = Counter(tuple(t["name"] for t in rows[i]["targets"]) for i, _ in pairs)
    return dict(participant_components=sorted(sizes, reverse=True),
                per_participant=sorted(counts.values(), reverse=True),
                drop_one=sorted([len(pairs)-max(counts.values()), len(pairs)-min(counts.values())]),
                per_name_pair=sorted(groups.values(), reverse=True))


def build(rows):
    by = defaultdict(list)
    left, nearest, order = {}, {}, {}
    for i, r in enumerate(rows):
        if len(r["targets"]) != 2 or not all(r[k] for k in ("visible", "unique", "clean")):
            continue
        t, u = r["targets"]
        sign = lambda a: 0 if abs(a) <= 1e-10 else (1 if a > 0 else -1)
        left[i] = t["side"] == r["order"]
        order[i] = sign(u["point"][0] - t["point"][0])
        nearest[i] = tuple(sign((math.dist(o["point"], r["hands"][0])
                                 - math.dist(o["point"], r["hands"][1])) / 1920)
                           for o in (t, u))
        require(t["side"] != u["side"] and (r["gold"][0] == -1) == left[i] and
                list(nearest[i]) == r["near"] and order[i] == r["xorder"], "reconstruction")
        by[(t["name"], u["name"], *r["classes"])].append(i)
    result = {k: set() for k in ("any", "within", "cross", "fold", "fixed", "strict", "local", "ready")}
    outside = [set() for _ in range(4)]
    for ids in by.values():
        for i, j in combinations(ids, 2):
            if left[i] == left[j]:
                continue
            p = (i, j) if left[i] else (j, i)
            a, b = rows[i], rows[j]
            local = a["local"] and b["local"]
            result["any"].add(p)
            if local:
                result["local"].add(p)
            if a["person"] == b["person"]:
                if (a["video"], a["clip"]) != (b["video"], b["clip"]):
                    result["within"].add(p)
                continue
            result["cross"].add(p)
            fixed = order[i] == order[j] and a["order"] == b["order"]
            if a["fold"] != b["fold"]:
                if fixed and nearest[i] == nearest[j]:
                    for r in (a, b):
                        outside[r["fold"]].add(r["person"])
                continue
            result["fold"].add(p)
            if fixed:
                result["fixed"].add(p)
                if nearest[i] == nearest[j]:
                    result["strict"].add(p)
                    if local:
                        result["ready"].add(p)
    return result, list(map(len, outside))


def run(data, audit, out):
    import scipy
    require(digest(audit/"summary.json") == SUMMARY, "frozen main summary")
    meta = json.loads((audit/"seal.json").read_bytes())
    require(digest(data/"seal.json") == meta["data"] and
            digest(data/"rows.json") == json.loads((data/"seal.json").read_bytes())["rows"] and
            digest(audit/"matching.json") == meta["files"]["matching.json"], "input drift")
    rows = json.loads((data/"rows.json").read_bytes())
    matched = json.loads((audit/"matching.json").read_bytes())
    groups = json.loads((audit/"summary.json").read_bytes())["groups"]
    clips, people = [(r["video"], r["clip"]) for r in rows], [r["person"] for r in rows]
    edges, outside = build(rows)
    counts = {}
    for k, pairs in edges.items():
        e = groups[k]
        require(len(pairs) == e["edges"], "edge set size")
        counts[k] = [len(pairs)]
        for units, tag, field in ((clips, "clips", "pairs"), (people, "people", "max_person_disjoint")):
            chosen = matched[k][tag]
            value = packing(pairs, units)
            require(value == len(chosen) == e[field] and all(tuple(p) in pairs for p in chosen)
                    and len({units[i] for p in chosen for i in p}) == 2*value, "packing discrepancy")
            counts[k].append(value)
        print(k, counts[k], flush=True)
    extra = components(rows, matched["strict"]["clips"])
    print(out.resolve(), "participants outside", outside, extra)
    dump(out, dict(summary=SUMMARY, scipy=scipy.__version__, counts=counts,
                   participant_support_other_folds=outside, strict=extra))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    run(*cli.parse_args().paths)
