"""MQ98 trajectory audit from private observations and primary outputs.

python -BI scripts/mq98_audit.py FRAME SCORE OUTPUT.json
Separates changed actions from changed image means. Cross-task matching is
descriptive only. Do not use realized roles as pre-query information.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from math import lcm
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import held, require, write
from mq98_extract import frames, PLAN
from mq98_check import best, actions
from mq98_plan import Belief, plan, run as walk

NAMES = ("edge", "balanced", "greedy", "greedy_balanced", "one", "optimal")


@lru_cache(maxsize=8192)
def paths(task, api, ks, ys, w, mode):
    """Enumerate all action paths, using a unit charge in twentieths."""
    depth = 1 if mode == "one" else 2

    def enumerate_paths(ids, remaining):
        stop, g = best(ys, w, ids)
        fallback = {i: ((), g) for i in ids}
        total = sum(w[i] for i in ids)
        if not remaining or stop == 20*total:
            return stop, fallback
        candidates = []
        for u, v in actions(api, ks, ids):
            code = u[0] if api == "id" else max(ks[i] for i in u)+1
            balance = -abs(sum(w[i] for i in u)-sum(w[i] for i in v))
            now = best(ys, w, u)[0]+best(ys, w, v)[0]-total
            x, left = enumerate_paths(u, remaining-1)
            y, right = enumerate_paths(v, remaining-1)
            score = x+y-total
            if mode == "edge":
                priority = (0,)
            elif mode == "balanced":
                priority = (balance,)
            elif mode in ("greedy", "greedy_balanced"):
                if now <= stop:
                    continue
                priority = (now, balance if mode == "greedy_balanced" else 0)
            else:
                if score <= stop:
                    continue
                priority = (score,)
            results = {i: ((code,)+p, z) for i, (p, z) in {**left, **right}.items()}
            candidates.append((priority, score, results))
        if not candidates:
            return stop, fallback
        _, score, results = max(candidates, key=lambda z: z[0])
        return score, results

    value, pred = enumerate_paths(tuple(range(len(ks))), depth)
    beliefs = Belief(task, ks, w)
    tree = plan(beliefs, api, depth, 1, "optimal" if mode == "one" else mode)
    require(tree.value == value, "action value")
    for i, expected in pred.items():
        steps = []

        def observe(which, j):
            require(which == api, "query type")
            steps.append(j)
            return j == i if api == "id" else ks[i] >= j

        guess, calls = walk(tree, observe)
        require(calls == len(steps) and (tuple(steps), guess) == expected, "observed path")
    return pred


def one_row(x, y, hist):
    task, d, chain, pool, sizes, _, allowed = x
    cells = hist.get((task, d, len(pool), len(allowed), chain))
    ks = tuple(sizes[i] for i in allowed)
    ys = ks if task == "count" else tuple(int(bool(k)) for k in ks)
    sizes = Counter(ys)
    m = lcm(*sizes.values())
    w = tuple((cells[v]+1)*m//sizes[v] if cells else 1 for v in ys)
    j = allowed.index(y[0])
    require(ys[j] == y[1], "true reply")
    return {(api, k): paths(task, api, ks, ys, w, k)[j] for api in ("id", "side") for k in NAMES}


def changes(a, b, truth):
    first, x = a
    other, y = b
    gain = 20*(int(x == truth)-int(y == truth))-len(first)+len(other)
    return dict(first=first[:1] != other[:1], path=first != other, prediction=x != y,
                any=first != other or x != y, better=gain > 0, worse=gain < 0)


def rowindex(api, name):
    keys = [(p, i, c, k) for p in ("uniform", "fit") for i in ("id", "side")
            for c in (0, 1, 4) for k in ("zero", "one", "edge", "balanced", "greedy",
                                         "greedy_balanced", "optimal")]
    return keys.index(("fit", api, 1, name))


def audit(frame, score):
    hist, by_image = defaultdict(Counter), defaultdict(list)
    for key, x, y in frames(frame):
        if not held(key[0]):
            hist[x[0], x[1], len(x[3]), len(x[6]), x[2]][y[1]] += 1
        else:
            by_image[key[0]].append((x, y))
    counts, joins = defaultdict(Counter), Counter()
    with gzip.open(score/"images.gz", "rt") as f:
        matrices = {(im, task): (n, mat) for im, task, n, mat in map(json.loads, f)}
    indices = {(api, k): rowindex(api, k) for api in ("id", "side") for k in NAMES}
    checked = 0
    for im, rows in by_image.items():
        events, pairs, n, totals = defaultdict(Counter), defaultdict(set), Counter(), Counter()
        for x, y in rows:
            t = x[0]
            n[t] += 1
            # Tag post hoc alignment. Never pass a pairing key to the planner.
            shared = (x[1], tuple(x[3]), tuple(x[6]))
            for label, extra in (("observable", ()), ("chain", (x[2],)), ("anchor", (x[2], y[0]))):
                pairs[label, shared+extra].add(t)
            outcomes = one_row(x, y, hist)
            for (api, name), (path, guess) in outcomes.items():
                totals[t, api, name, "correct"] += int(guess == y[1])
                totals[t, api, name, "calls"] += len(path)
                if name != "optimal":
                    events[t, api, name].update(changes(outcomes[api, "optimal"],
                                                       (path, guess), y[1]))
        for key, c in events.items():
            group = counts["/".join(key)]
            group["images"] += 1
            for k, v in c.items():
                group[k+"_rows"] += v
                group[k+"_images"] += v > 0
        for level in ("observable", "chain", "anchor"):
            joins[level] += any(len(v) == 2 and label == level for (label, _), v in pairs.items())
        for t, count in n.items():
            expected, mat = matrices.pop((im, t))
            require(expected == count, "image rows")
            for (api, mode), index in indices.items():
                acc, calls = mat[index]
                require(abs(count*acc-totals[t, api, mode, "correct"]) < 1e-7 and
                        abs(count*calls-totals[t, api, mode, "calls"]) < 1e-7, "image replay")
                checked += 1
    require(not matrices, "coverage")
    return dict(plan=PLAN, comparisons=dict(counts), matched_images=dict(joins), verified_image_policies=checked)


if __name__ == "__main__":
    a, s, out = map(Path, sys.argv[1:])
    result = audit(a, s)
    print(result["matched_images"], result["verified_image_policies"])
    write(out, result)
