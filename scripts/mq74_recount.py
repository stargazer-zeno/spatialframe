"""MQ74 recount from independent files and post-hoc paired policy diagnostics.

python -B scripts/mq74_recount.py MQ23 MQ57 MQ60 ROOT
Checks historical training links, paired outcome changes and supportive groups.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

from mq8_data import dump, checked
from mq16_fit import load, require
from mq23_join import iou
from mq73_external import index

SEED = 20261227


def count(rows):
    d = defaultdict(lambda: [set() for _ in range(4)])
    for r in rows:
        if r["h"] is not None:
            k = int(r["y"] != r["h"])*2+r["h"]
            d[r["noun"]][k].add(r["sha"])
    def possible(slots):
        return all(len(set.union(*u)) >= n for n in range(1, 5) for u in combinations(slots, n))
    return sum(map(possible, d.values()))


def origin(old, first, second, rows, summary):
    files, prior, _, _ = index(first, second)
    previous = set(prior.values())
    people = {p["person"]: p for p in checked(old/"main", "people.jsonl", "seal.json")}
    source = checked(old/"main", "links.jsonl", "seal.json")
    byperson = defaultdict(list)
    for r, t in zip((r for r in rows if r["h"] is not None), source, strict=True):
        p = people[t["pose"]]
        require(p["person"] == r["person"] and files[p["photo"]] == r["sha"]
                and p["left"] == r["h"] and t["name"] == r["noun"] and
                r["y"] == t["side"] and r["iou"] == t["iou"], "original links")
        byperson[p["person"]].append(t)
    dual = [g for g in byperson.values() if len(g) == 2 and g[0]["side"] != g[1]["side"]
            and g[0]["name"] != g[1]["name"] and not iou(g[0]["obj"], g[1]["obj"])]
    shared = [r for r in rows if r["sha"] in previous and r["panel"] < 0]
    require(all(r["new"] == (r["sha"] not in previous) for r in rows), "prior filtering")
    for k, data in dict(all=rows, first=[r for r in rows if r["panel"] == 0],
                        second=[r for r in rows if r["panel"] == 1],
                        others=[r for r in rows if r["sha"] not in previous and not r["shared"]]).items():
        for mode in ("covered", "strict"):
            z = [r for r in data if mode == "covered" or r["strict"]]
            require(count(z) == summary[k][mode]["four_distinct"], "four slots")
    return dict(original=len(source), extra_prior=len(shared), disjoint_dual=len(dual))


def check(table, name, ref):
    z = []
    for r in table:
        a, h, y, left = [r[k] for k in ("action", name, "side", "left")]
        true_action = left if y == 0 else 1-left
        z.append((a == true_action, h == left, int(a != h) == y))
    ok_a, ok_h, ok_y = np.array(z).T
    np.testing.assert_array_equal(ok_a == ok_h, ok_y)
    require(len(z) == ref["n"] and ok_y.sum() == ref["correct"] and
            (ok_a & ok_h).sum() == ref["both_right"] and
            (~ok_a & ~ok_h).sum() == ref["both_wrong"] and
            ok_a.sum() == ref["fix_identity"]["correct"] and
            ok_h.sum() == ref["fix_action"]["correct"], "paths")
    return ok_y.astype(int)


def policy(table, refs):
    check(table, "identity", refs["all"])
    pairs = [p for p in table if p["pose"] in (0, 1)]
    before = check(pairs, "identity", refs["common"])
    after = check(pairs, "pose", refs["pose"])
    groups, ix = np.unique([r["noun"] for r in pairs], return_inverse=True)
    delta = after-before
    n = len(groups)
    change = np.bincount(ix, weights=delta)
    den = np.bincount(ix)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    z = change[draws].sum(1)/den[draws].sum(1)
    return dict(n=len(pairs), nouns=n, gain=int(sum(delta > 0)), harm=int(sum(delta < 0)),
                pp=float(100*delta.mean()), ci=np.percentile(100*z, [2.5, 97.5]).tolist(),
                noun_win=int(sum(change > 0)), noun_loss=int(sum(change < 0)))


def run(old, first, second, root):
    summary = load(root/"final/summary.json")
    rows = load(root/"final/rows.json")
    z = origin(old, first, second, rows, summary["cohorts"])
    z["switch"] = {k: policy(load(first/"score"/(k+".json")), r) for k, r in summary["paths"].items()}
    print(z)
    dump(root/"recount.json", z)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "first", "second", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
