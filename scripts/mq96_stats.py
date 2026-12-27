"""Compute MQ96 pair statistics and controls from sealed train projections.

python -BI scripts/mq96_stats.py BLIND TARGETS NEW_DIR
Only summary.json is suitable for publication. No learned image parameters.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import mq96_blind as blind
import mq96_targets as targets
from mq96_input import key, held, require, write, PLAN

TYPES = ("empty_both", "one_empty", "same", "disjoint", "contain", "partial")
EVENTS = (*TYPES, "shared_change", "same_category_change", "changed", "same_ref",
          "high_overlap", "changed_high", "changed_low", "ambiguous_member")
RULES = ("count_bin", "one", "empty", "all_boxes", "category", "biggest", "edge")
FIELDS = (*EVENTS, *RULES, "kept", "added", "removed")


def majority(c):
    return min(c, key=lambda i: (-c[i], i))


def fit_counts(data, scenes):
    hist, total = defaultdict(Counter), Counter()
    for im, rows in data.items():
        if not held(im):
            for r, y in zip(rows, scenes[im][1]):
                k = min(3, len(y))
                hist[r[7]][k] += 1
                total[k] += 1
    return {k: majority(v) for k, v in hist.items()}, majority(total)


def lexicon(names):
    result = {}
    for i, name in names.items():
        phrases = {name, name+"s", name+"es"}
        if name.endswith("y"):
            phrases.add(name[:-1]+"ies")
        if name == "person":
            phrases.update("man men woman women boy boys girl girls kid kids child children "
                           "baby babies guy guys lady ladies people player players".split())
        result[i] = {tuple(key(w) for w in s.split()) for s in phrases}
    return result


def pick(row, boxes, lex):
    words = tuple(row[3])
    grams = {words[i:i+n] for i in range(len(words)) for n in (1, 2, 3) if i+n <= len(words)}
    subset = [a for a in boxes if lex[a[1]] & grams] or boxes
    require(subset, "no candidates")

    def rank(a, axis):
        idx, _, x, y, w, h = a
        u, v = x+w/2, y+h/2
        return ({"l": u, "r": -u, "t": v, "b": -v, "": -w*h}[axis], x, y, w, h, idx)

    def first(axis):
        return {min(subset, key=lambda a: rank(a, axis))[0]}

    return {a[0] for a in subset}, first(""), first(row[6])


def correct(rows, boxes, labels, lex, counts):
    all_ids = {a[0] for a in boxes}
    table, default = counts
    flags = []
    for row, y in zip(rows, labels):
        match, big, edge = pick(row, boxes, lex)
        flags.append((table.get(row[7], default) == min(len(y), 3), len(y) == 1,
                      not y, y == all_ids, y == match, y == big, y == edge))
    return flags


def kind(a, b):
    if not (a and b):
        return int(bool(a or b))
    if a == b:
        return 2
    if a.isdisjoint(b):
        return 3
    return 4 if a < b or b < a else 5


def feats(a, b, cats, same_ref, u, v, ambiguous, x, y):
    t = kind(a, b)
    s = a & b
    change = a ^ b
    common = int(t >= 4)
    related = common and bool({cats[i] for i in s} & {cats[i] for i in change})
    high = len(u & v)*2 >= len(u | v)
    diff = a != b
    return (*(t == k for k in range(6)), common, related, diff, same_ref,
            high, high and diff, not high and diff, ambiguous,
            *(m and n for m, n in zip(x, y)), len(s), len(change)/2, len(change)/2)


class Panel:
    def __init__(self):
        self.n = self.pairs = self.groups = 0
        self.acc = np.zeros((4, len(FIELDS)))

    def add(self, a, refs):
        self.n += 1
        self.pairs += len(a)
        weights = Counter(refs)
        self.groups += len(weights)
        w = np.asarray([1/weights[r] for r in refs])
        self.acc[0] += a.sum(axis=0)
        self.acc[1] += a.max(axis=0) > 0
        self.acc[2] += a.mean(axis=0)
        self.acc[3] += (w @ a)/len(weights)

    def report(self):
        value = dict(images=self.n, pairs=self.pairs, ref_pairs=self.groups)
        for i, name in enumerate(("total", "support_images", "macro", "macro_refs")):
            fields = FIELDS if i != 1 else EVENTS + RULES
            value[name] = {f: (round(float(z/self.n), 9) if i > 1 else float(z))
                           for f, z in zip(fields, self.acc[i])}
        return value


def score(data, scenes, names):
    counts = fit_counts(data, scenes)
    known = blind.vocabulary(data)
    lex = lexicon(names)
    results = dict(protocol=PLAN, fields=list(FIELDS), bins=len(counts[0]), fallback=counts[1])
    for h, fold in ((False, "fit"), (True, "hold")):
        panels = defaultdict(Panel)
        for im in sorted(data):
            if held(im) != h:
                continue
            rows = data[im]
            boxes, labels = scenes[im]
            cats = {i: c for i, c, *_ in boxes}
            flags = correct(rows, boxes, labels, lex, counts)
            words = [set(r[3]) for r in rows]
            ys = defaultdict(set)
            for r, s in zip(rows, labels):
                ys[r[2]].add(s)
            ambiguous = [len(ys[r[2]]) > 1 for r in rows]
            vals, refs, idx = [], [], defaultdict(list)
            for i, j, tags in blind.groups(rows, known):
                a, b = rows[i][0], rows[j][0]
                for k in tags:
                    idx[k].append(len(vals))
                refs.append((min(a, b), max(a, b)))
                vals.append(feats(labels[i], labels[j], cats, a == b, words[i], words[j],
                                  ambiguous[i] or ambiguous[j], flags[i], flags[j]))
            if vals:
                matrix = np.asarray(vals, dtype=np.float64)
                for k, pick_ids in idx.items():
                    panels[k].add(matrix[pick_ids], [refs[j] for j in pick_ids])
        results[fold] = {k: p.report() for k, p in panels.items()}
        for k, p in results[fold].items():
            m = p["macro"]
            print(fold, k, p["images"], p["pairs"], m["shared_change"], m["partial"],
                  int(p["support_images"]["partial"]), m["edge"], flush=True)
    return results


def run(b, t, out):
    require(not out.exists(), "existing output")
    data = blind.load(b)
    names, scenes = targets.load(t, b, data)
    results = score(data, scenes, names)
    out.mkdir()
    write(out/"summary.json", results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
