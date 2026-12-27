"""Recompute selection, cohort, geometry, text margins and intervals from projections.

python -BI scripts/mq95_check.py MQ94 FRAME PROJECTED FIT SCORE NEW_JSON
Independent arithmetic shares the original blind projections and gold extraction.
No network or model inference is used.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np


def check(value, target):
    if value != target:
        raise ValueError((value, target))


def read(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def split(im):
    return int(sha256(b"mq94/"+im.encode()).hexdigest()[:16], 16) % 10 > 6


def project(base, root, tables):
    raw, items, ys, counts = {}, {}, {}, Counter()
    for i in range(10):
        d = root/str(i)
        rows = (r for r in read(base/"shards"/f"{i}.jsonl.gz") if r[3] in ("verify", "choose") and r[4] == "X")
        for j, row in enumerate(rows):
            raw[i*1000000+j] = row
        for uid, x in read(d/"inputs.gz"):
            check(uid in items, False)
            items[uid] = x
        for a, (k, y) in zip(read(d/"risk.gz"), read(d/"gold.gz"), strict=True):
            uid, m, flags, paired, words, role, program, kind = a
            check(uid, k)
            check(paired, uid in items)
            counts[m, "raw", y] += 1
            if uid >= 0:
                check((flags, m), (raw[uid][5], raw[uid][3]))
                counts[m, "dual", y] += 1
                if (flags % 8) == 7:
                    counts[m, "strict", y] += 1
            if paired:
                counts[m, "paired", y] += 1
                ys[uid] = y
            if m == "choose":
                counts[m, "first", 1] += int((words, y) in [("lr", 1), ("rl", -1)])
                counts[m, "program", 1] += int((program, y) in [("lr", 1), ("rl", -1)])
            if m == "verify" and uid >= 0:
                counts[m, "role", 1] += int((role, y) in [("o", 1), ("s", -1)])
    check(len(raw), 338156)
    check(len(ys), 83841)
    for mode, entry in tables.items():
        for level in ("raw", "dual", "strict", "paired"):
            for y, k in [(1, "pos"), (-1, "neg"), (0, "unknown")]:
                check(counts[mode, level, y], entry["table"][level][k])
    for label, tag in (("first", "question_first"), ("program", "program_first")):
        check(counts["choose", label, 1], tables["choose"]["table"]["raw_diagnostics"][tag])
    check(counts["verify", "role", 1], tables["verify"]["table"]["dual_diagnostics"]["o_yes_s_no"])
    return raw, items, ys


def rebuild(raw, items, frame, base):
    clusters = defaultdict(list)
    for k, (im, a, b, mode, _, flags, order, text, template, word) in raw.items():
        if flags % 8 != 7:
            continue
        first, second = [a, b] if order else [b, a]
        clusters[im, mode, template, first, 0].append((k, second))
        clusters[im, mode, template, second, 1].append((k, first))
    expected = set()
    for (im, m, _, _, slot), bag in clusters.items():
        for (u, p), (v, q) in combinations(bag, 2):
            if p != q:
                expected.add((im, m, slot, u, v))
    pairs = list(read(frame/"pairs.jsonl.gz"))
    check(len(pairs), len(expected))
    for *key, fresh in pairs:
        expected.remove(tuple(key))
    check(len(expected), 0)
    center = {im: boxes for im, w, h, boxes in read(base/"graph/centers.jsonl.gz")}
    keys = {sha256(t.encode()).hexdigest()[:32]: t[0] for t in ["left", "right"]}
    special = 0
    for k, q in items.items():
        im, a, b, m, _, _, order, text, template, _ = raw[k]
        check([im, m, text, template], [q[n] for n in ("im", "mode", "text", "template")])
        x, y = (a, b) if order else (b, a)
        check([x, y], q["objects"])
        direct = "".join(keys.get(t, "") for t in q["seen_words"])
        cue = q["cue"]
        special += int(direct != cue)
        left = center[im][x][0] < center[im][y][0]
        valid = cue in (("l", "r") if m == "verify" else ("lr", "rl"))
        agree = left if m == "choose" or cue == "l" else not left
        check(q["geo"], int(valid)*(2*int(agree)-1))
    return pairs, special


def features(q):
    terms = q["seen_words"]
    return set(terms).union(a+" "+b for a, b in zip(terms, terms[1:]))


def verify(mode, data, gold, pairs, fit, stats):
    bundle = np.load(fit/(mode+".npz"))
    weight = bundle["weight"]
    ids = list(map(int, bundle["ids"]))
    terms = set()
    for uid in ids:
        if not split(data[uid]["im"]) and gold[uid] != 0:
            terms.update(features(data[uid]))
    check(len(terms), len(weight)-1)
    vocab = dict(zip(sorted(terms), weight[1:]))
    names = ["positive", "negative", "majority", "memory", "masked", "linear", "boxes"]
    if mode == "choose":
        names.extend(["first", "last"])
    table = {}
    values = bundle["values"]
    bundle.close()
    for i, k in enumerate(ids):
        margin = weight[0]+sum(vocab.get(t, 0.) for t in sorted(features(data[k])))
        a = values[i]
        check(int(a[5]), 1 if margin > 0 else -1)
        check(int(a[6]), data[k]["geo"])
        table[k] = a
    grouped = defaultdict(list)
    fresh_images = set()
    for im, kind, slot, u, v, new in pairs:
        if mode != kind or not split(im):
            continue
        q, r = data[u], data[v]
        clean = (q["masked"][1-slot] == r["masked"][1-slot] and
                 [a != b for a, b in zip(q["mentions"], r["mentions"])] == [bool(slot), not slot])
        if new and clean:
            fresh_images.add(im)
        grouped[im].append((table[u] == gold[u]) & (table[v] == gold[v]) & bool(gold[u] and gold[v]))
    check(len(fresh_images), stats["views"]["fresh_clean"]["images"])
    means = np.asarray([np.mean(grouped[g], axis=0) for g in sorted(grouped)])
    np.testing.assert_allclose(means.mean(axis=0), [stats["views"]["all"]["both"][k] for k in names])
    rng = np.random.default_rng(20261227)
    delta = np.column_stack((means[:, 6]-means[:, 5], means[:, 6]-means[:, 2]))
    n = len(means)
    rep = []
    for _ in range(200):
        ind = rng.integers(0, n, (50, n))
        rep.extend([(np.bincount(row, minlength=n) @ delta)*100/n for row in ind])
    bounds = np.quantile(rep, [.025, .975], axis=0)
    np.testing.assert_allclose(bounds.T, [stats["differences"][k]["ci"] for k in ("linear", "majority")],
                               atol=1e-9)
    return dict(rows=len(ids), hold_images=n, pairs=sum(map(len, grouped.values())), intervals=2)


def run(base, frame, root, fit, score, out):
    result = json.loads((score/"summary.json").read_bytes())
    sources = json.loads((score/"selection.json").read_bytes())
    raw, data, gold = project(base, root, sources["modes"])
    pairs, outside = rebuild(raw, data, frame, base)
    checks = {m: verify(m, data, gold, pairs, fit, r) for m, r in result["results"].items()}
    for mode, values in result["results"].items():
        gap = sources["modes"][mode]["gap"]
        check(values["pass_screen"], values["views"]["fresh_clean"]["images"] >= 630
              and gap <= .10 and min(t["pp"] for t in values["differences"].values()) >= 5
              and min(t["ci"][0] for t in values["differences"].values()) > 0)
    audit = dict(coverage=len(raw), eligible=len(data), pairs=len(pairs), modes=checks, outside_cue=outside,
                 hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in score.glob("*.json")})
    with out.open("x") as f:
        print(json.dumps(audit, indent=2, sort_keys=True), file=f)
    print(out.resolve(), audit)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
