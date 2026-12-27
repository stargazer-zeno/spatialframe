"""Independent MQ98 checks using the frozen per-question state streams.

python -BI scripts/mq98_check.py FRAME COVERAGE_JSON SCORE OUTPUT.json
Verify action budgets via closed-form values and an independent one/two-bit
enumeration. Recompute primary paired comparisons from image-level records.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import groupby, combinations
import json
from math import lcm
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import held, require, write
from mq98_extract import frames, TASKS, PLAN
from mq98_support import DETAILS


def best(ys, mass, ids):
    sums = Counter()
    for j in ids:
        sums[ys[j]] += mass[j]
    label = max(sums, key=lambda k: (sums[k], -k))
    return 20*sums[label], label


def free(ys, mass, api, b):
    value = {i: sum(v for k, v in zip(ys, mass) if k == i) for i in set(ys)}
    if api == "side":
        return sum(sorted(value.values(), reverse=True)[:2**b])
    return max(v+sum(sorted((w for w, k in zip(mass, ys) if k != label),
                            reverse=True)[:b]) for label, v in value.items())


def actions(api, ks, seq):
    if api == "id":
        for i in seq:
            yield (i,), tuple(j for j in seq if i != j)
    else:
        for t in range(1, max(ks)+1):
            l = tuple(j for j in seq if ks[j] < t)
            r = tuple(j for j in seq if ks[j] >= t)
            if l and r:
                yield l, r


def final_read(api, ks, ys, mass, ids, price):
    top, g = best(ys, mass, ids)
    result = {i: (g, 0) for i in ids}
    if len(set(ys[j] for j in ids)) < 2:
        return top, result
    tax = price * sum(mass[j] for j in ids)
    for left, right in actions(api, ks, ids):
        a, i = best(ys, mass, left)
        b, j = best(ys, mass, right)
        if a+b-tax > top:
            top = a+b-tax
            result = {idx: (i if idx in left else j, 1) for idx in ids}
    return top, result


@lru_cache(maxsize=16384)
def oracle(api, ks, ys, mass, price, b):
    ids = tuple(range(len(ys)))
    static, label = best(ys, mass, ids)
    val, guesses = static, {j: (label, 0) for j in ids}
    if b == 1:
        val, guesses = final_read(api, ks, ys, mass, ids, price)
    if b == 2 and len(set(ys)) > 1:
        for left, right in actions(api, ks, ids):
            a, u = final_read(api, ks, ys, mass, left, price)
            c, v = final_read(api, ks, ys, mass, right, price)
            result = a+c-price*sum(mass)
            if result > val:
                val = result
                guesses = {k: (z, calls+1) for k, (z, calls) in {**u, **v}.items()}
    require(val == sum(w*(20*(guesses[j][0] == ys[j])-price*guesses[j][1])
                       for j, w in enumerate(mass)), "expected utility")
    if price == 0:
        require(val == 20*free(ys, mass, api, b), "information limit")
    return val/(20*sum(mass)), guesses


def row_results(x, y, table):
    t, direction, chain, pool, counts, shape, allowed = x
    ks = tuple(counts[i] for i in allowed)
    labels = tuple(int(i > 0) if t == "exist" else i for i in ks)
    hist = table.get((t, direction, len(pool), len(allowed), chain))
    n = Counter(labels)
    scale = lcm(*n.values())
    train = tuple((1+hist[value])*scale//n[value] if hist else 1 for value in labels)
    require(labels[allowed.index(y[0])] == y[1], "locator")
    for name, w in (("fit", train), ("uniform", (1,)*len(allowed))):
        for api in ("id", "side"):
            for cost in (0, 1, 4):
                for b, mode in enumerate(("zero", "one", "optimal")):
                    value, answers = oracle(api, ks, labels, w, cost, b)
                    guess, calls = answers[allowed.index(y[0])]
                    yield f"{name}/{api}/{cost}/{mode}", int(guess == y[1]), calls, value


def verify_panels(rows, table, summary, support):
    totals, sums, counts = defaultdict(Counter), defaultdict(Counter), Counter()
    panels = summary["panels"]
    for (im, task), g in groupby(sorted(rows, key=lambda z: (z[0][0], z[1][0])),
                                lambda z: (z[0][0], z[1][0])):
        data = list(g)
        n = len(data)
        counts[task] += 1
        seen = set()
        for key, x, y in data:
            allowed_counts = {x[4][i] for i in x[6]}
            values = allowed_counts if task == "count" else set(map(bool, allowed_counts))
            seen.add(len(values) > 1)
            totals[task]["rows"] += 1
            totals[task]["ambiguous"] += len(values) > 1
            totals[task]["unchanged"] += y[1] == (len(x[3]) if task == "count" else bool(x[3]))
            for tag, hit, calls, predicted in row_results(x, y, table):
                sums[task][tag, "correct"] += hit/n
                sums[task][tag, "calls"] += calls/n
                sums[task][tag, "expected"] += predicted/n
        totals[task]["mixed"] += len(seen) > 1
    output = {}
    for t in TASKS:
        p = support["hold"]["panels"][t+"/visible"]
        z = totals[t]
        require(p["images"] == counts[t] == panels[t]["images"] and p["mixed_images"] == z["mixed"]
                and all(p["totals"][k] == z[k] for k in ("ambiguous", "rows", "unchanged")), "population")
        for (tag, name), v in sums[t].items():
            require(abs(panels[t]["binary"][tag][name]-v/counts[t]) < 1e-8, tag+" "+name)
        output[t] = dict(verified_scalars=len(sums[t]), images=counts[t], **z)
    return output


def paired(score, summary):
    order = [f"{prior}/{api}/{price}/{mode}" for prior in ("uniform", "fit") for api in ("id", "side")
             for price in (0, 1, 4)
             for mode in ("zero", "one", "edge", "balanced", "greedy", "greedy_balanced", "optimal")]
    by = defaultdict(list)
    with gzip.open(score/"images.gz", "rt") as f:
        for im, task, n, matrix in map(json.loads, f):
            require(held(im) and n > 0, "hold images")
            m = np.asarray(matrix)
            by[task].append(m[:, 0]-.05*m[:, 1])
    verified = 0
    for t in TASKS:
        a = np.stack(by[t])
        p = summary["panels"][t]
        for i, name in enumerate(order):
            if name.split("/")[2] == "1":
                require(abs(a[:, i].mean()-p["binary"][name]["utility"]) < 1e-8, "utility")
        d = []
        for key in p["paired"]:
            api, other = key.split("/")
            d.append(a[:, order.index("fit/"+api+"/1/optimal")]-a[:, order.index("fit/"+api+"/1/"+other)])
        z = np.array(d).T
        rng = np.random.default_rng(9801)
        draws = []
        for _ in range(2000):
            idx = rng.integers(len(z), size=len(z))
            draws.append(z[idx].mean(axis=0))
        limits = np.percentile(draws, [2.5, 97.5], axis=0)
        for j, item in enumerate(p["paired"].values()):
            require(abs(item["mean"]-z[:, j].mean()) < 1e-8 and
                    np.allclose(limits[:, j], item["ci95"], atol=1e-8, rtol=0), "bootstrap")
            verified += 1
    return verified


def run(frame, coverage, score, out):
    summary = json.loads((score/"summary.json").read_bytes())
    support = json.loads(coverage.read_bytes())
    require(summary["plan"] == support["plan"] == PLAN and
            summary["details"] == support["details"] == DETAILS, "plan")
    table = defaultdict(Counter)
    hold = []
    for key, x, y in frames(frame):
        if held(key[0]):
            hold.append((key, x, y))
        else:
            table[x[0], x[1], len(x[3]), len(x[6]), x[2]][y[1]] += 1
    hist = json.loads((score/"hist.json").read_bytes())["counts"]
    require(table == {tuple(k): {int(i): j for i, j in v.items()} for k, v in hist if len(k) == 5},
            "train-only priors")
    counts = verify_panels(hold, table, summary, support)
    print(counts, flush=True)
    verified = paired(score, summary)
    write(out, dict(primary=counts, intervals=verified, train_cells=len(table), costs=[0, .05, .2],
                    priors=["fit", "uniform"], budgets=[0, 1, 2], fields=["correct", "calls", "expected"]))
    print("recomputed intervals", verified)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
