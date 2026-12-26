"""Post-hoc training prevalence control on MQ38 edge distances.

Run mq38_balance.py RUN NEW to recompute thresholds without changing the
main experiment. Input is the sealed public-training join, outputs are
thresholds, predictions and descriptive aggregate checks.
"""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq31_audit import interval
from mq38_rules import split, accept
from mq38_source import SEALS, PINS

HERE = Path(__file__).resolve().parent


def cut(rows, positives, total):
    """Exact integer class weighting. Largest maximizing cut, including endpoints."""
    yes = sum(r["keep"] for r in rows)
    no = len(rows)-yes
    require(0 < yes < len(rows) and 0 < positives < total, "both classes required")
    costs = (-(total-positives)*yes, positives*no)
    bins = defaultdict(int)
    for r in rows:
        bins[r["edge"]] += costs[r["keep"]]
    level = sorted(bins)
    score = best = 0
    threshold = "never"
    for i, d in enumerate(level):
        score += bins[d]
        if score >= best:
            best = score
            threshold = "always" if i+1 == len(level) else d+(level[i+1]-d)/2
            if i+1 < len(level) and threshold >= level[i+1]:
                threshold = d
    return threshold


def auc(rows):
    """Smaller distance should favor keeping the observed side."""
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        counts[r["edge"]][r["keep"]] += 1
    a = b = twice = 0
    for level in sorted(counts):
        no, yes = counts[level]
        twice += (2*a+yes)*no
        a += yes
        b += no
    return twice/(2*a*b) if a and b else None


def discrimination(rows, common):
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["name"]].append(r)
    per = {k: auc(v) for k, v in by_name.items()}
    v = [x for k, x in per.items() if k in common and x is not None]
    return dict(n=len(rows), keep=sum(r["keep"] for r in rows), auc=auc(rows),
                total_names=len(per), excluded=len(per)-len(v), common=len(v),
                equal_common=float(np.mean(v)) if v else None)


def fold(single, masked, noun):
    photos = {r["photo"] for r in single if r["name"] == noun}
    def eligible(rows):
        return [r for r in rows if r["name"] != noun and r["photo"] not in photos]
    real, hidden = eligible(single), eligible(masked)
    p, n = sum(r["keep"] for r in real), len(real)
    return dict(real_p=cut(real, p, n), real_half=cut(real, 1, 2),
                hidden_p=cut(hidden, p, n), hidden_half=cut(hidden, 1, 2))


def compare(rows, decisions, key, base):
    bins = defaultdict(list)
    for r, a in zip(rows, decisions):
        bins[r["photo"]].append(int(a[key] == r["keep"])-int(a[base] == r["keep"]))
    deltas = [x for values in bins.values() for x in values]
    return dict(saved=deltas.count(1), lost=deltas.count(-1),
                delta=sum(deltas)/len(deltas), **interval(bins))


def analyze(rows, previous):
    single, masked = split(rows)
    require(len(single) == len(previous) > 0, "cohort")
    names = {r["name"] for r in single}
    cuts = {k: fold(single, masked, k) for k in sorted(names)}
    decisions = []
    for r, prior in zip(single, previous):
        decision = {k: int(accept(r["edge"], threshold)) for k, threshold in cuts[r["name"]].items()}
        for key, main in (("real_p", "edge"), ("hidden_half", "masked")):
            require(decision[key] == (prior[main] == r["slot"]), "main prediction changed")
        decisions.append(decision)
    stats = {}
    for key in decisions[0]:
        ok = [r["keep"] == d[key] for r, d in zip(single, decisions)]
        wrong = [r["keep"] for r, d in zip(single, decisions) if not d[key]]
        stats[key] = dict(hit=sum(ok), reject=len(wrong), saved=len(wrong)-sum(wrong), lost=sum(wrong))
    delta = {k+"_minus_"+b: compare(single, decisions, k, b) for k, b in (
        ("real_p", "hidden_half"), ("hidden_p", "hidden_half"), ("real_p", "hidden_p"),
        ("real_half", "hidden_half"), ("real_p", "real_half"))}
    def mixed(data):
        labels = defaultdict(set)
        for r in data:
            labels[r["name"]].add(r["keep"])
        return {k for k, v in labels.items() if len(v) == 2}
    common = mixed(single) & mixed(masked)
    return dict(single=discrimination(single, common), masked=discrimination(masked, common),
                policies=stats, differences=delta), dict(cuts=cuts, predictions=decisions)


def run(source, out):
    seal = load(source/"seal.json")
    require(seal["pins"] == PINS and seal["mq23"] == SEALS, "unverified sources")
    verify(source, seal["files"])
    verify(HERE, seal["code"])
    out.mkdir()
    summary, inventory = {}, {}
    for key in SEALS:
        summary[key], data = analyze(load(source/(key+"_rows.json")), load(source/(key+"_decisions.json")))
        dump(out/(key+".json"), data)
        inventory[key+".json"] = digest(out/(key+".json"))
        print(key, summary[key]["policies"])
    dump(out/"summary.json", summary)
    inventory["summary.json"] = digest(out/"summary.json")
    dump(out/"seal.json", dict(files=inventory, source=digest(source/"seal.json"), code=digest(Path(__file__)),
         protocol=digest(HERE.parent/"reports/mq38_missing/supplement.md")))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
