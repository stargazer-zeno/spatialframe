"""Cross-check policies, paired changes and full random count distributions.

python -B scripts/mq114_audit.py MQ16 BLIND PIN RESULTS NEW_JSON
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq30_data import labels, LOWER, plan
from mq77_inputs import load, MODELS
from mq77_policy import require
from mq114_score import frozen


def counts(groups, change, use):
    """Count assignments by dynamic programming over individual rows."""
    total = Counter({0: 1})
    for group in groups:
        k = int(sum(use[group]))
        ways = [Counter() for _ in range(k+1)]
        ways[0][0] = 1
        for i in group:
            for j in range(k, 0, -1):
                for delta, n in ways[j-1].items():
                    ways[j][delta+int(change[i])] += n
        merged = Counter()
        for a, x in total.items():
            for b, y in ways[k].items():
                merged[a+b] += x*y
        total = merged
    return total


def recount(d, y, key, report):
    groups = defaultdict(list)
    out = {k: [] for k in ("R", "M", "C", "S", "A")}
    for i, (part, code, z, crop, h, r) in enumerate(zip(
            d["part"], d["code"], d["full"], d["crop"], d["h"], d[key+"R"], strict=True)):
        first = 1 if z >= 1 else -1 if z <= -1 else 0
        second = 1 if crop >= 1 else -1 if crop <= -1 else 0
        if first:
            groups[part, code].append(i)
        m = first*h if first else r
        out["R"].append(r)
        out["M"].append(m)
        out["C"].append(r if first*second == -1 else m)
        out["S"].append(m if second else r)
        out["A"].append(m if first*second == 1 else r)
    change = (np.array(out["M"]) == y).astype(int)-(np.array(out["R"]) == y).astype(int)
    for arm in ("C", "A"):
        use = d["use_"+arm]
        alt = np.array(out["R"])
        for group in groups.values():
            order = sorted(group, key=lambda i: (-abs(d["full"][i]), d["ids"][i]))
            for i in order[:sum(use[group])]:
                alt[i] = out["M"][i]
        out["G"+arm] = alt
        dist = counts(groups.values(), change, use)
        ref = report["random"][arm]
        n = int(sum(np.array(out["R"]) == y))
        require({str(n+k): str(v) for k, v in dist.items()} == ref["counts"], "random mass")
    for k, v in out.items():
        np.testing.assert_array_equal(v, d[key+k])
    for name in ("all", "foot", "leg"):
        take = np.ones(len(y), bool) if name == "all" else d["part"] == name
        correct = {k: set(np.flatnonzero((np.array(v) == y) & take)) for k, v in out.items()}
        row = report[name]
        require({k: len(v) for k, v in correct.items()} == row["correct"], "totals")
        for contrast, stats in row.items():
            if "_vs_" in contrast:
                a, b = contrast.split("_vs_")
                require(len(correct[a]-correct[b]) == stats["gain"] and
                        len(correct[b]-correct[a]) == stats["harm"], "paired count")
    return dict(decisions=len(y)*len(out), random_distributions=2, strata=len(groups))


def verify(source, root, pin, results, out):
    d = frozen(root, pin)
    _, idx, _, part = plan(source)
    np.testing.assert_array_equal(np.sort(d["ids"]), np.flatnonzero(np.isin(part, LOWER)))
    y = labels(idx, LOWER)[d["ids"]]
    report = load(results)
    data = {k: recount(d, y, k, report[k]) for k in MODELS}
    dump(out, dict(verified=data, results=digest(results)))
    print(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "pin", "results", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    verify(*vars(cli.parse_args()).values())
