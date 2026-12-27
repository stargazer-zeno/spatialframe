"""Independently count instance transitions and audit natural one-word edits.

python -BI scripts/mq96_check.py BLIND TARGETS SCORE OUTPUT.json
Uses sealed train projections. Extra word-level strata are exploratory only.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import mq96_blind as blind
import mq96_targets as targets
from mq96_input import key, require, write, held, LEX, PLAN

REVERSE = {frozenset([key(a), key(b)]) for a, b in [
    ("left", "right"), ("leftmost", "rightmost"), ("top", "bottom"), ("above", "below"),
    ("upper", "lower"), ("front", "back"), ("front", "behind"), ("nearest", "farthest"),
    ("closest", "furthest")]}
WORDS = {key(w) for w in LEX}
NAMES = ("empty_both", "one_empty", "same", "disjoint", "contain", "partial")
FIELDS = NAMES + ("shared_change", "same_category_change", "changed", "same_ref", "one", "empty")


def edit(a, b):
    if len(a) > len(b):
        a, b = b, a
    if len(a) == len(b):
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if len(diff) == 1 and frozenset(diff[0]) in REVERSE:
            return "reverse"
    if len(a)+1 == len(b):
        if any(t in WORDS and b[:i]+b[i+1:] == a for i, t in enumerate(b)):
            return "insert"
    return None


def transition(a, b):
    common = a & b
    if a == b:
        return "same" if a else "empty_both"
    if not a*b:
        return "one_empty"
    if not common:
        return "disjoint"
    return "contain" if common in (a, b) else "partial"


def tally(rows, boxes, labels, known):
    masks = {b[0]: 1 << j for j, b in enumerate(boxes)}
    cat = [b[1] for b in boxes]
    vals = [sum(masks[o] for o in y) for y in labels]

    def categories(mask):
        return {c for n, c in enumerate(cat) if mask & (1 << n)}

    bins = defaultdict(Counter)
    for i, j in combinations(range(len(rows)), 2):
        x, y = rows[i], rows[j]
        if x[3] == y[3]:
            continue
        both = x[4]*y[4]
        unseen = x[2] not in known and y[2] not in known
        which = ["all"]
        if both:
            which.append("spatial")
            if x[5]*y[5]:
                which.append("horizontal")
            if x[0] != y[0]:
                which.append("cross_ref")
            if unseen:
                which.append("new")
        e = edit(x[3], y[3]) if x[4] or y[4] else None
        if e:
            which.append(e)
            if unseen:
                which.append(e+"_unseen")
            if both:
                which.append(e+"_spatial")
        a, b = vals[i], vals[j]
        events = [transition(a, b)]
        if a != b:
            events.append("changed")
            if a & b:
                events.append("shared_change")
                if categories(a & b) & categories(a ^ b):
                    events.append("same_category_change")
        if x[0] == y[0]:
            events.append("same_ref")
        if a.bit_count() == b.bit_count() == 1:
            events.append("one")
        if not (a | b):
            events.append("empty")
        for k in which:
            bins[k]["pairs"] += 1
            bins[k].update(events)
    return bins


def check(b, t, s, out):
    data = blind.load(b)
    _, scenes = targets.load(t, b, data)
    known = {r[2] for i, rows in data.items() if not held(i) for r in rows}
    support = json.loads((b/"support.json").read_bytes())["counts"]
    result = json.loads((s/"summary.json").read_bytes())
    require(result["protocol"] == PLAN, "plan")
    report = dict(verified=list(FIELDS), exploratory={}, panels=0)
    for h, fold in ((False, "fit"), (True, "hold")):
        totals = defaultdict(Counter)
        images = defaultdict(Counter)
        macro = defaultdict(Counter)
        for im, rows in data.items():
            if held(im) != h:
                continue
            for name, c in tally(rows, *scenes[im], known).items():
                totals[name].update(c)
                images[name].update(c.keys())
                macro[name].update({k: v/c["pairs"] for k, v in c.items()})
        require(set(result[fold]) == {k for k in blind.MODES if support[fold][k+"_images"]}, "panels")
        extra = {}
        for name, c in totals.items():
            n = images[name]["pairs"]
            require(sum(c[k] for k in NAMES) == c["pairs"], "coverage")
            if name in blind.MODES:
                p = result[fold][name]
                require(support[fold][name+"_images"] == p["images"] == n, "images")
                require(support[fold][name+"_pairs"] == p["pairs"] == c["pairs"], "pairs")
                for keyname in FIELDS:
                    require(p["total"][keyname] == c[keyname] and
                            p["support_images"][keyname] == images[name][keyname] and
                            abs(p["macro"][keyname]-macro[name][keyname]/n) < 1e-8, keyname)
                for metric in ("macro", "macro_refs", "total"):
                    m = p[metric]
                    require(abs(m["changed_high"]+m["changed_low"]-m["changed"]) < 1e-8 and
                            m["added"] == m["removed"], metric)
                report["panels"] += 1
            else:
                extra[name] = dict(images=n, pairs=c["pairs"],
                                   supporting={k: images[name][k] for k in FIELDS},
                                   macro={k: round(macro[name][k]/n, 9) for k in FIELDS})
                print(fold, name, n, c["pairs"], images[name]["shared_change"])
        report["exploratory"][fold] = extra
    write(out, report)
    print("verified", report["panels"], "panels")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
