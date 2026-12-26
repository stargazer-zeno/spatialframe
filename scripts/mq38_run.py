"""MQ38 training-only single-hand audit and threshold comparison.

mq38_run.py HAKE HALPE MQ23 MQ16_PLAN MQ37_RUN NEW
Outputs local joins, folds and predictions plus an aggregate summary.
No MirrorQA answer files are required by this evaluation.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq23_hands import mirror
from mq23_transfer import verify
from mq24_data import names
from mq38_source import PINS, SEALS, read, rebuild
from mq38_rules import split, crossfit
from mq38_stats import summarize

PIN = "5b50711eee5d1bd91ff71af071ff15b795752f580f1fe18ec1c53ad15870d17b"
HERE = Path(__file__).resolve().parent


def questions(plan, prior):
    verify(prior, {"seal.json": PIN})
    verify(prior, load(prior/"seal.json")["files"])
    verify(prior, load(prior/"decisions.json")["files"])
    hand, held = mirror(plan)
    idx = checked(plan, "index.jsonl", "seal.json")
    pair = []
    for key in ("q4", "q8"):
        with np.load(prior/(key+".npz"), allow_pickle=False) as f:
            pair.append((f["index"], f["state"]))
    require(all(np.array_equal(x, y) for x, y in zip(*pair)), "prior drift")
    ids, state = pair[0]
    current = {idx[i]["id"]: int(v) for i, v in zip(ids, state)}
    require(len(current) == len(ids) == 240 and current.keys() <= hand.keys()
            and sum(abs(s) == 1 for s in current.values()) == 41, "hand selection")
    return {k: hand[k]["question"] for k in current if k in held}, current


def scope(held, states, vocabulary):
    matched = {k: names(q, vocabulary) for k, q in held.items()}
    def describe(keys):
        return dict(n=len(keys), matched=sum(bool(matched[k]) for k in keys),
                    unique_match=sum(len(matched[k]) == 1 for k in keys),
                    nouns=len(set().union(*(matched[k] for k in keys))))
    return set().union(*matched.values()), dict(holds=describe(held),
        unilateral_holds=describe([k for k in held if abs(states[k]) == 1]))


def run(hake, halpe, original, plan, prior, out):
    require(__debug__, "assertions required")
    held, states = questions(plan, prior)
    source = read(hake, halpe)
    out.mkdir()
    models = {}
    files = {}
    for version in SEALS:
        rows, flow = rebuild(source, original/version, version)
        single, masked = split(rows)
        folds, decisions = crossfit(single, masked)
        require(single and len(decisions) == len(single), "unilateral observations")
        # No MirrorQA labels or vocabulary filtering in the fit.
        familiar, coverage = scope(held, states, {r["name"] for r in single})
        paths = [version+"_"+name+".json" for name in ("rows", "folds", "decisions")]
        for filename, data in zip(paths, (rows, folds, decisions)):
            dump(out/filename, data)
            files[filename] = digest(out/filename)
        require(load(out/paths[2]) == decisions, "saved predictions")
        result = summarize(rows, single, decisions, folds, familiar)
        models[version] = dict(flow=flow, before_filter=len(rows), coverage=coverage, **result)
        print(version, len(rows), coverage, result["groups"]["all"]["hits"], result["supported"])
    summary = dict(results=models, seed=20261226, draws=10000,
                   supported=all(v["supported"] for v in models.values()))
    dump(out/"summary.json", summary)
    files["summary.json"] = digest(out/"summary.json")
    dump(out/"seal.json", dict(files=files, pins=PINS, mq23=SEALS, mq37=PIN,
         plan=digest(plan/"seal.json"), protocol=digest(HERE.parent/"reports/mq38_missing/protocol.md"),
         code={p.name: digest(p) for p in HERE.glob("mq38*.py")}))
    verify(out, load(out/"seal.json")["files"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("hake", "halpe", "original", "plan", "prior", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
