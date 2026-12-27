"""Recount MQ97 commitments from the frozen programs and ordinal scene tables.

python -BI scripts/mq97_check.py BLIND TRACE SCORE OUTPUT.json
This check uses the same trace, a separate role-counting algorithm (distinct
representatives) and an inverse-relation reconstruction of the choices.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_blind import verify
import mq97_trace as trace
from mq97_input import digest, held, require, write, PLAN, ROOT
from mq97_sense import EXT

KEYS = ("TR", "TD", "RD", "TRD", "RD_control", "RD_common", "TRD_control", "TRD_common")


def representatives(a, b, c):
    return bool(a and b and c and len(a | b) >= 2 and len(a | c) >= 2 and
                len(b | c) >= 2 and len(a | b | c) >= 3)


def changes(observations):
    result = Counter()
    for x in {i for _, t, r, ds in observations for i in (t, r, *ds)}:
        a = {q for q, t, _, _ in observations if x == t}
        b = {q for q, _, r, _ in observations if x == r}
        c = {q for q, _, _, ds in observations if x in ds}
        for k, left, right in (("TR", a, b), ("TD", a, c), ("RD", b, c)):
            if left and right and len(left | right) >= 2:
                result[k] += 1
        result["TRD"] += representatives(a, b, c)
        control = common = triple = shared = False
        if b and c:
            for p, t, r, ds in observations:
                if r != x or not ds:
                    continue
                for q, u, _, fs in observations:
                    if p == q or x not in fs or len(fs) < 2:
                        continue
                    control = True
                    same = bool((ds & fs)-{x}) if t == u else u in ds and t in fs
                    common |= same
                    if a-{p, q}:
                        triple = True
                        shared |= same
        result["RD_control"] += control
        result["RD_common"] += common
        result["TRD_control"] += triple
        result["TRD_common"] += shared
    return result


def recount(rows, attrs, edges, known):
    groups = defaultdict(list)
    rules = defaultdict(Counter)
    inv = {"left": "right", "front": "behind", "right": "left", "behind": "front"}
    for im, idx, text, used, evs in rows:
        for t, r, d, filters, ask in evs:
            pool = [i for i, props in enumerate(attrs) if
                    not any(props[k] != val for k, val in filters)]
            reverse = edges[inv[d]]
            require([i for i in pool if r in reverse[i]] == [t], "inverse relation alignment")
            ds = {i for i in pool if i not in used and attrs[t][0] == attrs[i][0] and r in edges[d][i]}
            diff = {i for i in ds if ask is not None and attrs[t][ask] != attrs[i][ask]}
            hits = Counter(a for i in pool for a in reverse[i])
            singleton = {a for a, n in hits.items() if n == 1}
            other = any(singleton.intersection(reverse[i]) for i in pool if i != t)
            best = sorted(pool, key=lambda i: -len(reverse[i]))
            stats = dict(rows=1, has_D=int(bool(ds)), second_D=int(len(ds) > 1),
                         unique_target=int(not other), unique_anchor=int(len(singleton) == 1),
                         feasible_anchors=len(singleton))
            for key, i in (("first", pool[0]), ("extreme", best[0]),
                           ("exclude", next(j for j in best if j != r))):
                stats[key] = int(t == i)
                if ask is not None:
                    stats[key+"_answer"] = int(attrs[t][ask] == attrs[i][ask])
            for k in (["main", "local"] if ask is not None else ["local"]):
                obs = (text, t, r, ds)
                groups[k+"_loose"].append(obs)
                fields = stats if k == "main" else {key: value for key, value in stats.items()
                                                     if not key.endswith("_answer")}
                rules[k].update(fields)
                if ds:
                    groups[k].append(obs)
                    rules[k+"_D"].update(fields)
                    if text not in known:
                        groups[k+"_new"].append(obs)
                if k == "main" and diff:
                    groups["main_answer"].append((text, t, r, diff))
    return groups, rules


def run(b, t, summary, out):
    verify(b)
    trace.verify(b, t)
    s = json.loads(summary.read_bytes())
    require(s["protocol"] == PLAN and s["extension"] == EXT == digest(ROOT/"extension.md"), "protocol")
    with gzip.open(b/"frame.gz", "rt") as f:
        known = {q for im, _, q, *_ in map(json.loads, f) if not held(im)}
    buckets = defaultdict(list)
    with gzip.open(t/"steps.gz", "rt") as f:
        for item in map(json.loads, f):
            buckets[item[0]].append(item)
    audit = dict(verified={}, roles=list(KEYS))
    for flag, fold in ((0, "fit"), (1, "hold")):
        stats, totals, rates, support = (defaultdict(Counter) for _ in range(4))
        n, order = Counter(), Counter()
        with gzip.open(t/"scenes.gz", "rt") as stream:
            for im, attrs, edges in map(json.loads, stream):
                if held(im) != flag:
                    continue
                order["scenes"] += 1
                order["all_nested"] += all(all(u <= v or u >= v for u in sets for v in sets)
                                           for sets in [list(map(set, seq)) for seq in edges.values()])
                if im not in buckets:
                    continue
                groups, rules = recount(buckets.pop(im), attrs, edges, known)
                for k, group in groups.items():
                    results = changes(group)
                    stats[k]["eligible_images"] += 1
                    stats[k]["eligible_steps"] += len(group)
                    for z in KEYS:
                        stats[k][z+"_images"] += results[z] > 0
                        stats[k][z+"_instances"] += results[z]
                for k, c in rules.items():
                    n[k] += 1
                    totals[k].update(c)
                    rates[k].update({z: v/c["rows"] for z, v in c.items() if z != "rows"})
                    support[k].update(z for z, v in c.items() if v)
        require(dict(order) == s[fold]["order"], "nested")
        require(stats == s[fold]["switches"], "role recount "+fold)
        require(totals.keys() == s[fold]["rules"].keys(), "rule groups")
        for k in totals:
            p = s[fold]["rules"][k]
            require(n[k] == p["images"], "images")
            if k.startswith("local"):
                require(not any(z.endswith("_answer") for z in p["totals"]), "intermediate denominator")
            for z in totals[k]:
                require(totals[k][z] == p["totals"][z], "sum "+z)
                if z != "rows":
                    require(abs(rates[k][z]/n[k]-p["macro"][z]) < 1e-8, "rate "+z)
                    require(support[k][z] == p["support"][z], "coverage "+z)
        audit["verified"][fold] = dict(switch_panels=len(stats), rule_panels=len(totals),
                                        rule_fields={k: sorted(totals[k]) for k in totals},
                                        main=totals["main"]["rows"], local=totals["local"]["rows"])
        print(fold, len(stats), len(totals), dict(n))
    require(not buckets, "leftover events")
    write(out, audit)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
