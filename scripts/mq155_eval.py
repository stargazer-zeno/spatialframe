"""MQ155 scoring functions called by mq155_score only after sealing the choices.

Align independently, preserve the established all-or-nothing actor rule as a
separate count and enumerate hypothetical actor pairs only for the ceiling.
"""
from collections import Counter
from itertools import combinations

from mq23_join import match
from mq31_audit import interval
from mq77_policy import require
from mq154_score import align, identify
from mq155_choose import ALLOCATION, POLICIES, assign


def partial(actors, refs, size):
    candidates = [dict(box=p, size=size, i=i) for i, p in enumerate(actors)]
    matched = [match(p, size, candidates) for p in refs]
    idx = [None if isinstance(m, str) else m["i"] for m in matched]
    if idx[0] == idx[1]:
        return [None, None]
    return idx


def mark(order, action, labels):
    """Keep an attributable single even if a different person's detection is missing."""
    choices = [None if i is None else action[i] for i in order]
    assigned = [None if j is None else labels[j] for j in choices]
    items = [int(i == x) for i, x in enumerate(assigned)]
    both_actors = None not in order
    return dict(items=items, single=sum(items), old_single=sum(items) if both_actors else 0,
                both=min(items), no_option=sum(j is None for j in action),
                without_link=sum(j is None for j in choices), swapped=int(assigned == [1, 0]),
                repeat=int(action[0] is not None and action[0] == action[1]))


def solution(actors, refs, size, objects, labels):
    matched = usable = horizontal = 0
    pool = {0, 1}.issubset(labels)
    for pair in combinations(actors, 2):
        order = align(pair, refs, size)
        if order is None:
            continue
        matched += 1
        usable += int(pool)
        horizontal += mark(order, assign(pair, objects)["horizontal"], labels)["both"]
    require(horizontal <= usable <= matched, "ceiling order")
    return dict(actor_pair=int(matched > 0), both_objects=int(pool), feasible=int(usable > 0),
                horizontal=int(horizontal > 0))


def score(row, refs, targets, size):
    actors, objects = row["people"], row["objects"]
    labels = [identify(b, targets) for b in objects]
    ceiling = solution(actors, refs, size, objects, labels)
    results = {}
    for policy in POLICIES:
        choice = row["choices"][policy]
        selected = [actors[i] for i in choice["indices"]]
        order = partial(selected, refs, size)
        whole = align(selected, refs, size)
        require((None if None in order else order) == whole, "alignment")
        pair = int(whole is not None)
        feasible = pair * ceiling["both_objects"]
        mistaken = int(not pair and not ceiling["both_objects"])
        record = dict(indices=choice["indices"], persons=[int(i is not None) for i in order],
                      pair=pair, feasible=feasible, miss_both=mistaken,
                      miss_actors=int(not pair and ceiling["both_objects"]),
                      miss_objects=int(pair and not ceiling["both_objects"]))
        require(feasible <= ceiling["feasible"] and pair <= ceiling["actor_pair"], "pair bounds")
        for mode in ALLOCATION:
            record[mode] = mark(order, choice["actions"][mode], labels)
            require(record[mode]["both"] <= feasible, "joint bound")
        require(record["horizontal"]["both"] <= ceiling["horizontal"], "order bound")
        results[policy] = record
    return dict(ceiling=ceiling, policies=results)


def effect(a, b):
    """Bootstrap photos, with all margins within a photo sampled as one block."""
    require(len(a) == len(b) and len(a) > 0, "no pairs")
    diff = {i: [u-v for u, v in zip(x, y, strict=True)] for i, (x, y) in enumerate(zip(a, b))}
    c = Counter(v for row in diff.values() for v in row)
    return dict(gain=c[1], loss=c[-1], net=c[1]-c[-1], paired=interval(diff))


def compare(rows, control, mode):
    candidates = [r["policies"]["support"] for r in rows]
    baseline = [r["policies"][control] for r in rows]
    def margins(policy):
        return dict(actors=[[p["pair"]] for p in policy], persons=[p["persons"] for p in policy],
                    feasible=[[p["feasible"]] for p in policy],
                    joint=[[p[mode]["both"]] for p in policy],
                    single=[p[mode]["items"] for p in policy])
    a, b = margins(candidates), margins(baseline)
    stats = {k: effect(a[k], b[k]) for k in a}
    stats["changed"] = sum(x["indices"] != y["indices"] for x, y in zip(candidates, baseline))
    return stats


def summarize(rows):
    totals = {}
    for name in POLICIES:
        chosen = [r["policies"][name] for r in rows]
        stats = {k: sum(p[k] for p in chosen) for k in ("pair", "feasible", "miss_both",
                                                       "miss_actors", "miss_objects")}
        stats["persons"] = sum(sum(p["persons"]) for p in chosen)
        for mode in ALLOCATION:
            counters = Counter()
            for p in chosen:
                counters.update({k: v for k, v in p[mode].items() if k != "items"})
            counters["allocation_loss"] = stats["feasible"] - counters["both"]
            stats[mode] = counters
        totals[name] = stats
    c = Counter()
    for row in rows:
        c.update(row["ceiling"])
    return dict(n=len(rows), ceilings=c, totals=totals)


def focused(rows):
    """Compact fixed subgroup counts for the primary allocation only."""
    c = Counter(n=len(rows))
    for r in rows:
        for k in ("score", "support"):
            p = r["policies"][k]
            c[k+"_pair"] += p["pair"]
            c[k+"_both"] += p["horizontal"]["both"]
            c[k+"_single"] += p["horizontal"]["single"]
        c["feasible"] += r["ceiling"]["feasible"]
        c["ordered"] += r["ceiling"]["horizontal"]
    return c
