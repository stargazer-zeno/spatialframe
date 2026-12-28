"""Apply the MQ16 training whitelist only after checking the MQ133 lock.

python -B scripts/mq133_score.py MQ16 MQ132 BLIND PIN NEW_JSON
Reports all masks, cluster intervals, path interactions and sensitivity panels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mq77_inputs import load
from mq77_policy import require
from mq101_audit import SEED, REPS, answers
from mq132_score import pairs
from mq133_lock import PARTS, BITS, ROUTES, read_locked
from mq133_stats import describe

PREVIOUS = "a256d1acdc5febb053b98f6d90a2013c0e6dec75d426959972a364f0cd0b042c"
same = np.testing.assert_array_equal


def margins(a, b):
    return dict(n=len(a), low=a.sum(0).tolist(), full=b.sum(0).tolist(),
                gain=(b > a).sum(0).tolist(), harm=(a > b).sum(0).tolist())


def stratify(d, ok, edges):
    """Endpoint routes are unordered. Keep left and right comparisons in the audit."""
    keys = np.asarray(["+".join(sorted(d["route"][[l, r]])) for l, r in edges])
    x = ok[edges[:, 0]] & ok[edges[:, 1]]
    answer = {}
    for key in sorted(set(keys)):
        ix = keys == key
        entry = margins(x[ix, 0], x[ix, -1])
        a, b = edges[ix].T
        delta = ok[:, -1].astype(int)-ok[:, 0]
        product = delta[a]*delta[b]
        product[d["route"][a] == d["route"][b]] = 0
        entry.update(cochange_plus=(product > 0).sum(0).tolist(),
                     cochange_minus=(product < 0).sum(0).tolist())
        answer[key] = entry
    return answer


def pair_panels(d, y, votes, edges, equal):
    a, b = edges.T
    require(np.all(y[a] == -1) and np.all(y[b] == 1), "pair orientation")
    for key in ("group", "part", "prompt"):
        same(d[key][a], d[key][b])
    require((d["source"][a] != d["source"][b]).all() and
            (d["sha"][a] != d["sha"][b]).all(), "same source or image")
    q = d["prompt"][a]
    counts = Counter(q)
    largest = [k for k, v in counts.items() if v == max(counts.values())]
    keep = ~np.isin(q, largest)
    ok = votes == y[:, None, None]
    hits = ok[a] & ok[b]
    repeats = votes[a] == votes[b]
    same(2*hits+repeats, ok[a].astype(int)+ok[b])
    panels = {"all": np.ones(len(a), bool), **{k: d["part"][a] == k for k in PARTS},
              "drop_largest": keep}
    panels = {k: describe(hits[m], d["group"][a[m]], q[m] if equal else None, repeats[m])
              for k, m in panels.items()}
    panels.update(route_pairs=stratify(d, ok, edges), largest_edges=max(counts.values()),
                  tied_at_max=len(largest))
    return panels, set(largest)


def single_panels(d, y, votes, edges, largest):
    hits = votes == y[:, None, None]
    parts = dict(all=np.ones(len(y), bool), **{k: d["part"] == k for k in PARTS})
    outside = ~np.isin(np.arange(len(y)), edges)
    panels = {**parts, "unpaired": outside, "drop_largest": ~np.isin(d["prompt"], list(largest))}
    result = {k: describe(hits[m], d["group"][m]) for k, m in panels.items()}
    for k, m in panels.items():
        result[k]["routes"] = {}
        for route in ROUTES:
            chosen = m & (d["route"] == route)
            result[k]["routes"][route] = margins(hits[chosen, 0], hits[chosen, -1])
        for b in BITS:
            same(hits[m, b].sum(0)-hits[m, 0].sum(0), hits[m, -1].sum(0)-hits[m, 15-b].sum(0))
    return result


def check_prior(result, old):
    for name, prior in (("L", "L"), ("GDSR", "M")):
        for key in ("all", *PARTS, "unpaired"):
            current = result["single"][key]["arms"][name]
            same(current["hits"], old["single"]["outside_any" if key == "unpaired" else key]["correct"][prior])
        for kind, mode in (("fixed", "by_pair"), ("exhaustive", "equal_prompt")):
            for key in ("all", *PARTS):
                record = old[kind]["all"] if key == "all" else old[kind]["parts"][key]
                current = result[kind][key]["arms"][name]
                for k in ("both", "repeated", "reversed"):
                    same(current["hits" if k == "both" else k], record["counts"][prior][k])
                same(current["pct"], record[mode][prior]["pct"])
                if name != "L":
                    np.testing.assert_allclose(current["ci95"], record[mode]["M-L"]["ci95"], atol=0.00011)


def main(source, previous, root, pin, out):
    d, locked = read_locked(previous, root, pin)
    y, images = answers(source, d["ids"])
    require(len(images) == 609 and images == set(d["sha"]) and np.isin(y, [-1, 1]).all(), "training rows")
    fixed, blocks = pairs(d, y, np.ones(len(y), bool))
    edges = np.concatenate(blocks)
    require(len(fixed) == 34 and len(np.unique(fixed)) == 68 and len(blocks) == 27
            and len(edges) == 120 and len(np.unique(edges)) == 96, "pair drift")
    votes = locked["votes"]
    fixed_result, fmax = pair_panels(d, y, votes, fixed, False)
    exhaustive, emax = pair_panels(d, y, votes, edges, True)
    result = dict(models=["q4", "q8"], seed=SEED, reps=REPS, same_largest=fmax == emax,
                  single=single_panels(d, y, votes, edges, emax), fixed=fixed_result, exhaustive=exhaustive)
    check_prior(result, load(previous/"precise.json", PREVIOUS))
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for section in ("single", "fixed", "exhaustive"):
        r = result[section]["all"]
        print(section, r["n"], r["units"], r["arms"]["GDSR"]["hits"],
              {k: v["avg_pp"] for k, v in r["contributions"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "root", "pin", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
