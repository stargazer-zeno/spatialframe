"""Count feasible four-query tests and shortcut hits on VISOR training data.

python -B scripts/mq88_audit.py DATA NEW
Outputs public summary.json and private matching records and file requirements.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mq8_data import digest, dump
from mq75_data import SEED, require
import mq88_data
from mq88_data import PLAN, PROTOCOL, sign, inventory
from mq88_match import possible, subsets, maximum, clip, key, first_each


def load(path):
    seal = json.loads((path/"seal.json").read_bytes())
    require(seal["plan"] == digest(PROTOCOL) == PLAN and
            seal["code"] == digest(Path(mq88_data.__file__)), "design or extraction changed")
    for f in ("images", "rows"):
        require(digest(path/(f+".json")) == seal[f], "derived input")
    return json.loads((path/"rows.json").read_bytes()), seal


def screening(rows):
    dual = [i for i, r in enumerate(rows) if len(r["targets"]) == 2]
    stages = dict(eligible=list(range(len(rows))), dual=dual)
    for k in ("visible", "unique", "clean"):
        dual = [i for i in dual if rows[i][k]]
        stages[k] = dual
    stages["local"] = [i for i, r in enumerate(rows) if r["local"]]
    stages["local_dual"] = [i for i in stages["dual"] if rows[i]["local"]]
    stages["local_clean"] = [i for i in dual if rows[i]["local"]]
    return stages


def describe(rows, ids):
    sub = [rows[i] for i in ids]
    keys = {key(r) for r in sub if len(r["targets"]) == 2}
    return dict(inventory(sub), keys=len(keys), local=sum(r["local"] for r in sub),
                multi=sum(r["multi"] for r in sub), reversed=sum(r["order"] for r in sub),
                by_fold=[sum(r["fold"] == k for r in sub) for k in range(4)])


def predictions(rows):
    # All old usable training queries in the other three folds, including singles.
    votes = [Counter() for _ in range(4)]
    for r in rows:
        for t, g in zip(r["targets"], r["gold"], strict=True):
            for f in range(4):
                if f != r["fold"]:
                    votes[f][t["name"]] += g
    result = {}
    for i, r in enumerate(rows):
        if len(r["gold"]) != 2:
            continue
        words = [sign(votes[r["fold"]][o["name"]]) for o in r["targets"]]
        d = {k: r[k] for k in ("near", "horizontal", "box", "mask")}
        d.update(left=[-1, -1], noun=words, joint=[-r["xorder"], r["xorder"]])
        result[i] = d
    return result


def score(rows, pred, ids, pairs=None):
    if not ids:
        return {}
    result = {}
    for k in pred[ids[0]]:
        counts = {i: sum(a == b for a, b in zip(rows[i]["gold"], pred[i][k], strict=True))
                  for i in ids}
        result[k] = dict(hits=sum(counts.values()), both=sum(n == 2 for n in counts.values()),
                         ties=sum(pred[i][k].count(0) for i in ids))
        if pairs is not None:
            result[k]["four"] = sum(counts[a] + counts[b] == 4 for a, b in pairs)
    return result


def flatten(pairs):
    return [i for pair in pairs for i in pair]


def evaluate(rows, pred, edges):
    chosen = maximum(rows, edges, clip)
    people = maximum(rows, edges, lambda r: r["person"])
    ids = flatten(chosen)
    raw = sorted(set(flatten(edges)))
    complete = sum(rows[a]["local"] and rows[b]["local"] for a, b in chosen)
    within = [sum(rows[a]["fold"] == rows[b]["fold"] == k for a, b in chosen) for k in range(4)]
    digest_counts = Counter(key(rows[a]) for a, _ in chosen)
    out = dict(edges=len(edges), candidates=describe(rows, raw), matched=describe(rows, ids),
               pairs=len(chosen), max_person_disjoint=len(people), local_pairs=complete,
               same_fold_pairs=within, top_key=max(digest_counts.values(), default=0),
               decisions=score(rows, pred, ids, chosen))
    return out, dict(clips=chosen, people=people)


def run(data, out):
    import networkx as nx
    rows, seal = load(data)
    stages = screening(rows)
    pred = predictions(rows)
    summary = dict(plan=PLAN, seed=SEED, networkx=nx.__version__, rgb=seal["rgb"],
                   source=seal["population"], stages={k: describe(rows, v) for k, v in stages.items()},
                   controls={k: score(rows, pred, stages[k]) for k in ("dual", "clean", "local_dual")},
                   groups={})
    edges = possible(rows, stages["clean"])
    print("opposite assignment edges", len(edges), flush=True)
    private = {}
    for k, pairs in subsets(rows, edges).items():
        report, private[k] = evaluate(rows, pred, pairs)
        summary["groups"][k] = report
        print(k, report["edges"], report["pairs"], report["same_fold_pairs"], flush=True)
    for k in ("fold", "fixed", "strict", "ready"):
        report = summary["groups"][k]
        require(sum(report["same_fold_pairs"]) == report["pairs"], "split")
        for rule in ("left", "noun"):
            require(report["decisions"].get(rule, {}).get("four", 0) == 0, "invariant baseline")
        if k != "fold":
            require(report["decisions"].get("joint", {}).get("four", 0) == 0, "order shortcut")
        if k in ("strict", "ready"):
            require(report["decisions"].get("near", {}).get("four", 0) == 0, "center shortcut")
    samples = first_each(rows, private["strict"]["clips"])
    selected = flatten(samples)
    absent = [rows[i]["file"] for i in selected if not rows[i]["local"]]
    require(len(set(absent)) == len(absent), "input list")
    summary["interface"] = dict(pairs=len(samples), frames=len(selected), missing=len(absent),
                                folds=[rows[a]["fold"] for a, _ in samples],
                                coverage_all_folds=len(samples) == 4,
                                local_all_folds=all(summary["groups"]["ready"]["same_fold_pairs"]))
    out.mkdir()
    dump(out/"matching.json", private)
    dump(out/"interface.json", dict(pairs=samples, missing=sorted(absent)))
    dump(out/"summary.json", summary)
    dump(out/"seal.json", dict(data=digest(data/"seal.json"),
         files={p.name: digest(p) for p in out.iterdir()}))
    print((out/"summary.json").resolve(), summary["interface"], digest(out/"summary.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=2, type=Path)
    run(*cli.parse_args().paths)
