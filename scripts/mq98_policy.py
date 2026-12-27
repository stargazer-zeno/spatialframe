"""Fit frequency tables, freeze priors and replay bounded binary policies.

python -BI scripts/mq98_policy.py FRAME NEW_DIR
Selects actions on the observable state only. The reward is exact match
minus the price of the actual reads. No visual or motor model is fitted.
"""
from collections import defaultdict, Counter
from functools import lru_cache
import gzip
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import digest, held, require, write
from mq98_extract import frames, TASKS, PLAN, ROOT
from mq98_support import DETAILS
from mq98_plan import belief, plan, replay, majority

COSTS = (0, 1, 4)
INTERFACES = ("id", "side")
PRIORS = ("uniform", "fit")
MODES = ("edge", "balanced", "greedy", "greedy_balanced", "optimal")
VERSUS = ("greedy", "balanced", "greedy_balanced", "one")
# Axis names in the private sufficient-statistics matrix.
COLS = ("correct", "calls", "utility", "expected", "call_zero", "call_two")
ROWS = [(a, i, cost, mode) for a in PRIORS for i in INTERFACES
        for cost in COSTS for mode in ("zero", "one", *MODES)]


def cell(x):
    return x[0], x[1], len(x[3]), len(x[6]), x[2]


def coarse(x):
    return x[0], x[1], len(x[3]), x[2]


def setup(x, prior):
    counts = [x[4][i] for i in x[6]]
    return belief(x[0], counts, prior)


def fit(rows):
    hist, images = defaultdict(Counter), defaultdict(list)
    for (im, _, _, _), x, y in rows:
        if held(im):
            continue
        for key in ((x[0],), coarse(x), cell(x)):
            hist[key][y[1]] += 1
        images[(im, x[0])].append((x, y[1]))
    errors = defaultdict(list)
    for (_, task), items in images.items():
        num = 0
        for x, correct in items:
            b = setup(x, hist[cell(x)])
            num += plan(b, "id", 0, 0, "optimal").guess != correct
        errors[task].append(num/len(items))
    return dict(hist), {t: float(np.mean(errors[t])) for t in TASKS}


@lru_cache(maxsize=2048)
def allot(b, position):
    """Compute all choices for one state, then use one-bit replay."""
    performance = []
    truth = b.answers[position]
    for interface in INTERFACES:
        for price in COSTS:
            for mode in ("zero", "one", *MODES):
                cap = {"zero": 0, "one": 1}.get(mode, 2)
                name = "optimal" if cap < 2 else mode
                tree = plan(b, interface, cap, price, name)
                guess, calls = replay(tree, b, position)
                exact = int(guess == truth)
                performance.append([exact, calls, exact-calls*price/20, tree.value/(20*sum(b.weights)),
                                    int(calls == 0), int(calls == 2)])
    return np.array(performance, dtype=np.float64)


def outcomes(x, y, tables, errors):
    task, _, _, pool, ks, _, allowed = x
    truth = y[1]
    pos = allowed.index(y[0])
    prior = tables.get(cell(x))
    u, b = setup(x, None), setup(x, prior)
    require(b.answers[pos] == truth, "identity alignment")
    a = np.concatenate([allot(u, pos), allot(b, pos)], axis=0)
    require(a.shape == (len(ROWS), len(COLS)), "shape")
    block = a[:, 3].reshape(-1, len(MODES)+2)
    require(np.all(block[:, -1]+1e-12 >= block.max(axis=1)), "expected bound violated")
    guess = plan(b, "id", 0, 0, "optimal").guess
    query = len(set(b.answers)) > 1
    extremes = b.answers[0] != b.answers[-1]
    require(query == extremes, "endpoint shortcut")
    direct = dict(task_only=int(majority(tables[(task,)]) == truth),
                  coarse=int(majority(tables.get(coarse(x), tables[(task,)])) == truth),
                  zero=int(guess == truth), unseen_cell=int(not prior), need=int(query),
                  empty=int(not pool), unanimous_error=int(not query and guess != truth))
    # Whole-identity calls are kept separate from binary questions.
    for price in COSTS:
        for name, ask in (("never", False), ("always", True), ("type", errors[task] > price/20),
                          ("interval", query), ("extremes", extremes)):
            hit = int(ask or guess == truth)
            direct[f"{name}_{price}_acc"] = hit
            direct[f"{name}_{price}_calls"] = int(ask)
            direct[f"{name}_{price}_utility"] = hit-int(ask)*price/20
    return a, np.array(list(direct.values())), tuple(direct)


def label(row):
    return "/".join(map(str, row))


def rounded(n):
    return round(float(n), 9)


def intervals(differences):
    """Paired image bootstrap, common draws within each task."""
    rng = np.random.default_rng(9801)
    n, p = differences.shape
    values = np.empty((2000, p))
    for j in range(0, 2000, 20):
        idx = rng.integers(n, size=(20, n))
        values[j:j+20] = differences[idx].mean(axis=1)
    return np.quantile(values, [.025, .975], axis=0)


def compare(a):
    delta, tags, output = [], [], {}
    for interface in INTERFACES:
        i = ROWS.index(("fit", interface, 1, "optimal"))
        for op in VERSUS:
            j = ROWS.index(("fit", interface, 1, op))
            d = a[:, i, :]-a[:, j, :]
            use = d[:, 2]
            k = interface+"/"+op
            output[k] = dict(mean=rounded(use.mean()), accuracy_gap=rounded(d[:, 0].mean()),
                             calls_gap=rounded(d[:, 1].mean()), expected_gap=rounded(d[:, 3].mean()),
                             positive=int((use > 1e-9).sum()), negative=int((use < -1e-9).sum()),
                             changed=int((np.abs(d[:, :2]) > 1e-9).any(axis=1).sum()),
                             expected_positive=int((d[:, 3] > 1e-9).sum()))
            delta.append(use)
            tags.append(k)
    ci = intervals(np.stack(delta, axis=1))
    for j, k in enumerate(tags):
        output[k]["ci95"] = list(map(rounded, ci[:, j]))
    return output


def run(frame, out):
    require(digest(ROOT/"mq98_policy/details.md") == DETAILS and not out.exists(), "preflight")
    out.mkdir()
    tables, errs = fit(frames(frame))
    p = out/"hist.json"
    write(p, dict(errors=errs, counts=[[k, dict(c)] for k, c in sorted(tables.items())]))
    print("frequency table sealed", digest(p), len(tables), flush=True)
    grouped = defaultdict(list)
    with gzip.open(out/"images.gz", "xt", compresslevel=2) as f:
        for im, g in groupby(frames(frame), lambda r: r[0][0]):
            if not held(im):
                continue
            data = defaultdict(list)
            for (_, _, _, new), x, y in g:
                a, d, fields = outcomes(x, y, tables, errs)
                for k in [x[0], x[0]+("/chain" if x[2] else "/direct")]+([x[0]+"/new"] if new else []):
                    data[k].append((a, d))
            for tag, values in data.items():
                a = np.mean([v[0] for v in values], axis=0)
                d = np.mean([v[1] for v in values], axis=0)
                grouped[tag].append((len(values), a, d))
                if tag in TASKS:
                    print(json.dumps([im, tag, len(values), a[:, :2].tolist()], separators=(",", ":")), file=f)
    summary = dict(plan=PLAN, details=DETAILS, panels={}, train_type_error=errs, cell_count=len(tables),
                   cost_unit=0.05, bootstrap_draws=2000, seed=9801)
    for tag, vals in grouped.items():
        a = np.stack([v[1] for v in vals])
        direct = np.mean([v[2] for v in vals], axis=0)
        report = dict(rows=sum(v[0] for v in vals), images=len(vals),
                      whole={k: rounded(n) for k, n in zip(fields, direct)},
                      binary={label(row): dict(zip(COLS, map(rounded, line)))
                              for row, line in zip(ROWS, a.mean(axis=0))
                              if tag in TASKS or (row[0] == "fit" and row[2] == 1)})
        if tag in TASKS:
            report["paired"] = compare(a)
            print(tag, report["images"], report["paired"]["side/greedy"],
                  report["paired"]["id/greedy"], flush=True)
        summary["panels"][tag] = report
    write(out/"summary.json", summary)
    print(out.resolve(), digest(out/"summary.json"), plan.cache_info())


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
