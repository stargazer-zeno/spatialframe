"""Audit terminal CLEVR roles, substeps and position-only shortcuts.

python -BI scripts/mq97_score.py BLIND TRACE OUTPUT.json
Reads sealed local projections. All rules are symbolic diagnostics, never
model scores. Positions and query structure come from privileged metadata.
"""
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import mq97_blind as blind
import mq97_trace as trace
from mq97_input import ROOT, PLAN, digest, require, held, write
from mq97_sense import EXT
from mq97_trace import OPP

ROLES = ("TR", "TD", "RD", "TRD", "RD_control", "RD_common", "TRD_control", "TRD_common")


def resolve(event, used, attrs, edges):
    t, r, d, filters, column = event
    pool = {i for i, v in enumerate(attrs) if all(v[k] == x for k, x in filters)}
    require(pool.intersection(edges[d][r]) == {t} and t != r, "invalid target")
    other = pool-{t, r}
    same = {v for v in other if attrs[v][0] == attrs[t][0]}
    unused = same-set(used)
    foils = unused.intersection(edges[OPP[d]][r])
    diff = {v for v in foils if column is not None and attrs[v][column] != attrs[t][column]}
    stats = dict(other_candidates=len(other), other_shape=len(other-same), used_elsewhere=len(same-unused),
                 no_opposite=len(unused-foils), distractors=len(foils), changes=len(diff),
                 anchor_matches=int(r in pool))
    return pool, foils, diff, stats


def extremes(pool, r, d, edges):
    rank = lambda i: (-len(edges[OPP[d]][i]), i)
    return dict(first=min(pool), extreme=min(pool, key=rank), exclude=min(pool-{r}, key=rank))


def feasible(pool, d, edges):
    """Unknown anchor, with uniqueness enforced for the final spatial filter."""
    targets, n = set(), 0
    for v in edges[d]:
        selected = pool.intersection(v)
        if len(selected) == 1:
            n += 1
            targets.update(selected)
    return n, targets


def positions(events):
    index = defaultdict(lambda: defaultdict(list))
    for q, t, r, ds in events:
        choices = {(min(t, x), max(t, x)) for x in ds}
        index[t]["T"].append((q, choices))
        index[r]["R"].append((q, choices))
        for x in ds:
            index[x]["D"].append((q, {p for p in choices if x not in p}))
    n = Counter()
    for by_role in index.values():
        for pattern in ROLES[:4]:
            p = [set(q for q, _ in by_role[k]) for k in pattern]
            if all(p) and any(len(set(v)) == len(pattern) for v in product(*p)):
                n[pattern] += 1
        rd = [(a, b, any(z != q and z != v for z, _ in by_role["T"])) for (q, a), (v, b) in product(by_role["R"], by_role["D"]) if q != v]
        n["RD_control"] += any(a and b for a, b, _ in rd)
        n["RD_common"] += any(a & b for a, b, _ in rd)
        n["TRD_control"] += any(ok and a and b for a, b, ok in rd)
        n["TRD_common"] += any(ok and a & b for a, b, ok in rd)
    return n


class Panel:
    def __init__(self):
        self.totals = Counter()
        self.support = Counter()
        self.rates = Counter()
        self.n = 0

    def add(self, rows):
        if not rows:
            return
        self.n += 1
        c = Counter()
        for row in rows:
            c.update(row)
        self.totals["rows"] += len(rows)
        self.totals.update(c)
        self.support.update(k for k, v in c.items() if v)
        self.rates.update({k: v/len(rows) for k, v in c.items()})

    def finish(self):
        return dict(images=self.n, totals=dict(self.totals),
                    support={k: self.support[k] for k in self.rates},
                    macro={k: round(v/self.n, 9) for k, v in self.rates.items()} if self.n else {})


def nested(sets):
    chain = sorted(map(set, sets), key=len)
    return all(a <= b for a, b in zip(chain, chain[1:]))


def audit(rows, scene, known, panels, switches, causes, counts):
    attrs, edges = scene
    rules = defaultdict(list)
    groups = defaultdict(list)
    for _, _, text, used, events in rows:
        for ev in events:
            t, r, d, _, col = ev
            pool, ds, diff, reasons = resolve(ev, used, attrs, edges)
            n, ts = feasible(pool, d, edges)
            require(t in ts, "no actual anchor")
            outcomes = dict(has_D=bool(ds), second_D=len(ds) > 1, any_alternative=len(pool-{t, r}) > 0,
                            unique_target=len(ts) == 1, unique_anchor=n == 1, alternative_targets=len(ts)-1,
                            feasible_anchors=n, anchor_in_pool=r in pool, unseen=text not in known)
            for k, i in extremes(pool, r, d, edges).items():
                outcomes[k] = i == t
                if col is not None:
                    outcomes[k+"_answer"] = attrs[t][col] == attrs[i][col]
            for scope in ("local", "main") if col is not None else ("local",):
                counts[scope] += 1
                causes[scope].update(reasons)
                obs = {k: v for k, v in outcomes.items() if scope == "main" or not k.endswith("_answer")}
                if scope == "main":
                    obs["different_answer"] = bool(diff)
                rules[scope].append(obs)
                groups[scope+"_loose"].append((text, t, r, ds))
                if ds:
                    rules[scope+"_D"].append(obs)
                    groups[scope].append((text, t, r, ds))
                    if text not in known:
                        groups[scope+"_new"].append((text, t, r, ds))
                if scope == "main" and diff:
                    groups["main_answer"].append((text, t, r, diff))
    for scope, vals in rules.items():
        panels[scope].add(vals)
    for scope, items in groups.items():
        c = positions(items)
        target = switches[scope]
        target["eligible_images"] += 1
        target["eligible_steps"] += len(items)
        for k in ROLES:
            target[k+"_instances"] += c[k]
            target[k+"_images"] += int(c[k] > 0)


def run(b, t, out):
    require(digest(ROOT/"extension.md") == EXT and not out.exists(), "extension")
    frame = blind.verify(b)["counts"]
    replay = trace.verify(b, t)
    known, by_image = set(), defaultdict(list)
    with gzip.open(b/"frame.gz", "rt") as f:
        for im, _, text, *_ in map(json.loads, f):
            if not held(im):
                known.add(text)
    with gzip.open(t/"steps.gz", "rt") as f:
        for row in map(json.loads, f):
            by_image[row[0]].append(row)
    results = dict(protocol=PLAN, extension=EXT)
    total = 0
    for h, fold in ((False, "fit"), (True, "hold")):
        panels = defaultdict(Panel)
        switches, causes, counts = defaultdict(Counter), defaultdict(Counter), Counter()
        order = Counter()
        with gzip.open(t/"scenes.gz", "rt") as f:
            for im, attrs, edges in map(json.loads, f):
                if held(im) != h:
                    continue
                order["scenes"] += 1
                order["all_nested"] += int(all(nested(seq) for seq in edges.values()))
                if im not in by_image:
                    continue
                audit(by_image.pop(im), (attrs, edges), known, panels, switches, causes, counts)
        for k in ("main", "local"):
            p = frame[fold]
            require(p[k+"_images_ge1"] == panels[k].n, "images")
            require(counts[k] == p["main_rows" if k == "main" else "local_steps"], "support")
        total += counts["local"]
        results[fold] = dict(order=dict(order), switches=dict(switches), causes=dict(causes),
                             rules={k: v.finish() for k, v in panels.items()})
        print(fold, "strict main", dict(switches["main"]))
        print(fold, "rule counts", dict(panels["main"].totals))
    require(not by_image and total == replay["steps"], "steps")
    write(out, results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
