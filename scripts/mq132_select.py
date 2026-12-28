"""Freeze exact prompt identities, raw sources and M routes before any answers.

python -B scripts/mq132_select.py MQ16 MQ129 MQ131 NEW
Write a private roster in MQ16 order and public, answer-free pairing bounds.
"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq30_data import components, plan
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq130_select import SELECTED, PARTS

ROSTER = "b424587882fe903c84deb919b2769034dd35e30400fda174628793fe6f96241e"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq132_pairs/protocol.md"
LISTS = ("D", "R", "X", "C")
same = np.testing.assert_array_equal


def keys(rows):
    code = {}
    result = []
    for row in rows:
        value = (row["question"], tuple(row["options"]))
        result.append(code.setdefault(value, len(code)))
    return np.asarray(result)


def possible(prompt, source, use):
    """Most disjoint cross-source pairs without conditioning on answers."""
    pairs = cap = groups = items = 0
    for key in set(prompt[use]):
        ix = np.flatnonzero(use & (prompt == key))
        if len(ix) < 2:
            continue
        counts = Counter(source[ix])
        n = sum(counts.values())
        pairs += (n*n-sum(c*c for c in counts.values()))//2
        cap += min(n//2, n-max(counts.values()))
        groups += int(len(counts) > 1)
        items += n if len(counts) > 1 else 0
    return dict(n=int(use.sum()), prompts=len(set(prompt[use])), usable_prompts=groups,
                usable_rows=items, cross_source_pairs=pairs, disjoint_upper=cap)


def main(src, prior, last, out):
    public, idx, _, parts = plan(src)
    seal(last/"selected", ROSTER)
    old = array(last/"selected/roster.npz")
    seal(prior/"selected", SELECTED)
    route = array(prior/"selected/selection.npz")
    for k in ("ids", "part", "group"):
        same(route[k], old[k])
    ix = np.argsort(old["ids"])
    d = {k: old[k][ix] for k in ("ids", "group", "sha", "part", *LISTS)}
    ids = d["ids"]
    rows = [public[i] for i in ids]
    same(d["sha"], [r["sha"] for r in rows])
    same(d["part"], parts[ids])
    same(d["group"], components(public, idx)[ids])
    require(len(ids) == len(set(ids)) == len(set(d["sha"])) == 609, "distinct original images")
    d.update(prompt=keys(rows), source=np.asarray([idx[i]["group"] for i in ids]),
             route=route["kind"][ix])
    same(d["C"], d["route"] == "single")
    same(d["D"], d["route"] == "direct")
    require(not (d["R"] & ~d["C"]).any() and not (d["X"] & ~d["C"]).any(), "routing")
    for k in ("part", "group"):
        require(len(set(zip(d["prompt"], d[k]))) == len(set(d["prompt"])), "split prompt")
    edges = np.asarray([(i, j) for i, j in combinations(range(len(ids)), 2)
                        if d["prompt"][i] == d["prompt"][j] and d["source"][i] != d["source"][j]])
    masks = dict(all=np.ones(len(ids), bool), **{k: d["part"] == k for k in PARTS},
                 **{k: d[k] for k in LISTS})
    report = dict(sources=len(set(d["source"])), components=len(set(d["group"])),
                  routes=dict(Counter(d["route"])), panels={})
    for k, use in masks.items():
        v = possible(d["prompt"], d["source"], use)
        count = use[edges].sum(1)
        same(v["cross_source_pairs"], sum(count == 2))
        v.update(cross_boundary=int(sum(count == 1)), any_partner=len(set(edges[use[edges]].tolist())))
        report["panels"][k] = v
    out.mkdir()
    np.savez(out/"roster.npz", **d)
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)), roster=ROSTER, routes=SELECTED,
         files={k: digest(out/k) for k in ("roster.npz", "coverage.json")}))
    print(report["panels"]["all"], digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=4, type=Path)
    main(*parser.parse_args().paths)
