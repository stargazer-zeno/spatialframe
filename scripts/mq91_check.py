"""Independent MQ91 audit of the design, recorded logits and paired statistics.

python -B scripts/mq91_check.py BASE INPUTS CAPTURE DECODE SCORE OUT_JSON
Run from the repository root. Only read the training answers after validating
the sealed inputs and every prediction. OUT_JSON contains aggregate checks.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from mq8_data import IMAGES, digest, dump
from mq30_data import plan, labels, LOWER

PLAN = "194ad9a0d0c15ce903ae85ef021817ed473b9252ea6eb6aa730faae7b8dcaed2"
INPUTS = "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64"
REV = "9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79"
AUDIT = "638f6e7d8fe8dca66d40ebd9fcaa5fb1175631d39e299a63fca5e673fd015ea1"
SEED = 20261227
DIRECT = ("D", "LQ", "EQ", "NQ")
MAIN = DIRECT + ("LW", "EW", "LQm", "EQm", "LWm", "EWm")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def manifest(folder, names):
    data = load(folder/"seal.json")
    check(data["files"] == {n: digest(folder/n) for n in names}, "seal components")
    return data


def active(r):
    return bool(r["xy"] and r["dy"] and r["donor"] is not None)


def verify_design(meta, rows, coverage):
    public, idx, folds, parts = meta
    parents = list(range(len(public)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # Match the transitive closure over the whole inventory before subsetting.
    seen = {}
    for i, q in enumerate(public):
        for axis, value in enumerate((q["question"], idx[i]["group"], q["sha"])):
            parents[root(i)] = root(seen.setdefault((axis, value), i))
    ids = {r["i"] for r in rows}
    check(len(rows) == len(ids) == 609 and ids <= set(range(len(idx))), "inventory")
    for r in rows:
        i, donor = r["i"], r["donor"]
        p, im = public[i], r["photo"]
        check((p["name"], p["sha"], p["question"], p["options"]) ==
              (im["name"], im["sha"], r["question"], r["options"]), "prompt identity")
        check(digest(IMAGES/"images"/im["name"]) == im["sha"], "photo hash")
        check((parts[i], folds[i], root(i)) == (r["part"], r["fold"], r["group"]), "index")
        if donor is None:
            check(r["wrong"] is None, "no donor")
        else:
            check(donor in ids and public[donor]["question"] == r["wrong"] != r["question"]
                  and public[donor]["sha"] != p["sha"] and idx[i]["group"] != idx[donor]["group"]
                  and folds[i] == folds[donor] and parts[i] == parts[donor], "donor")
        if r["xy"]:
            a, b = r["xy"]
            check(a[0] < b[0] and r["h"] in (-1, 1) and all(
                0 <= x < im["size"][0] and 0 <= y+t < im["size"][1]
                for x, y in (a, b) for t in (0, r["dy"])), "candidate coordinates")
        else:
            check(r["h"] == r["dy"] == 0, "absent pose")
        check(not r["common"] or active(r), "common subset")
    for r in rows:
        if r["xy"] and r["donor"] is not None:
            parents[root(r["donor"])] = root(r["i"])
    check(all(root(r["i"]) == r["linked"] for r in rows), "donor closure")
    paired = [r for r in rows if r["xy"]]
    moved = [r for r in paired if r["dy"]]
    core = [r for r in rows if active(r)]
    common = [r for r in rows if r["common"]]
    sizes = {}
    for k, sample in (("all", rows), ("pair", paired), ("move", moved),
                      ("main", core), ("common", common)):
        sizes[k] = len(sample)
        check(coverage[k] == dict(n=len(sample), parts=dict(Counter(r["part"] for r in sample)),
              group=len({r["group"] for r in sample}), linked=len({r["linked"] for r in sample}),
              pilot=sum(r["pilot"] for r in sample), donors=len({r["donor"] for r in sample}-{None})),
              "published input counts")
    check(sizes == dict(all=609, pair=435, move=404, main=399, common=394)
          and coverage["main"]["linked"] == 90 and coverage["all"]["linked"] == 176,
          "design support")
    return sizes


def tile_count(size):
    """Enumerate aspect ratios by tile count, including the optional thumbnail."""
    w, h = size
    best, gap = 1, math.inf
    for n in range(1, 13):
        error = min(abs(w/h-x/(n//x)) for x in range(1, n+1) if n % x == 0)
        if error < gap or (error == gap and 2*w*h > n*448**2):
            best, gap = n, error
    return best + int(best > 1)


def signed(x):
    return int(x > 1e-12) - int(x < -1e-12)


def score_pair(pair, side, direct):
    """Read both color word variants independently in scalar double precision."""
    def mass(x, y):
        return max(x, y) + math.log1p(math.exp(-abs(x-y)))

    margins = []
    for z, swap in zip(pair, (1, -1), strict=True):
        check(len(z) == 10 and all(map(math.isfinite, z)), "token scores")
        value = z[1]-z[0] if direct else side*(mass(*z[8:10])-mass(*z[6:8]))
        margins.append(swap*value)
    return signed(sum(margins)/2), [signed(v) for v in margins], margins


def replay(r, raw, saved):
    conditions = MAIN if active(r) else DIRECT if r["xy"] else ("D",)
    expected = [k for k in conditions for _ in range(2)]
    ts = raw["tokens"]
    n = tile_count(r["photo"]["size"])
    views = 5 if active(r) else 3 if r["xy"] else 1
    check(raw["i"] == saved["i"] == r["i"] and raw["keys"] == expected and
          len(ts) == len(raw["logits"]) == len(expected), "question or condition order")
    check(raw["tiles"] == n and raw["views"] == views and all(
          type(v) is int and n*256 < v < 4096 for v in ts), "image and token lengths")
    width = 16384//max(ts)
    batches = [ts[i:i+width] for i in range(0, len(ts), width)]
    check(raw["calls"] == len(batches) and raw["padded"] == sum(max(b)*len(b) for b in batches),
          "language batches")
    pred, votes, costs, strength = {}, {}, {}, {}
    for i, k in enumerate(conditions):
        ix = slice(2*i, 2*i+2)
        pred[k], votes[k], strength[k] = score_pair(raw["logits"][ix], r["h"], k == "D")
        costs[k] = ts[ix]
    if not r["xy"]:
        pred.update(dict.fromkeys(DIRECT[1:], pred["D"]))
    pred["fixed"] = -r["h"]*pred["LQ"] if r["xy"] else pred["D"]
    check(saved["pred"] == pred and saved["votes"] == votes and saved["costs"] == costs,
          "decision, swap vote or costs")
    check(set(saved["strength"]) == set(conditions), "margin keys")
    for k in conditions:
        np.testing.assert_allclose(saved["strength"][k], strength[k], rtol=0, atol=1e-12)
    return pred, votes, costs


def verify_log(rows, capture, decode, metrics):
    saved = load(decode/"decisions.json")
    ledger = load(decode/"cost.json")
    totals, by_arm, full, hist = Counter(), {}, {}, Counter()
    decisions, votes, costs = [], [], []
    with (capture/"raw.jsonl").open() as stream:
        for j, (r, line, d) in enumerate(zip(rows, stream, saved, strict=True)):
            raw = json.loads(line)
            check(raw["j"] == j, "capture order")
            pred, pair, cost = replay(r, raw, d)
            decisions.append(pred)
            votes.append(pair)
            costs.append(cost)
            visual = raw["tiles"]*512
            hist[str(raw["tiles"])] += 1
            totals.update(inputs=2*len(pair), views=raw["views"], tiles=raw["views"]*raw["tiles"],
                          tokens=sum(raw["tokens"]), batches=raw["calls"], padded=raw["padded"])
            for k in pair:
                by_arm.setdefault(k, Counter()).update(inputs=2, tokens=sum(cost[k]), visual=visual)
            for k in DIRECT:
                full.setdefault(k, Counter()).update(tokens=sum(cost.get(k, cost["D"])), visual=visual)
    check(totals["inputs"] == 8616 and all(metrics[k] == v for k, v in totals.items()), "totals")
    equal = sum(c["EQ"] == c["NQ"] for c in costs if "EQ" in c)
    check(ledger["run"] == metrics and ledger["tile_hist"] == hist and ledger["equal_EN"] == equal
          and ledger["conditions"] == by_arm and ledger["full_arms"] == full, "cost ledger")
    return decisions, votes, costs


def verify_seals(inputs, capture, decode):
    check(digest(inputs/"seal.json") == INPUTS, "input revision")
    design = manifest(inputs, ("rows.json", "coverage.json"))
    cap = manifest(capture, ("raw.jsonl",))
    dec = manifest(decode, ("decisions.json", "cost.json"))
    scripts = Path(__file__).resolve().parent
    check(digest(scripts.parent/"reports/mq91_internvl/protocol.md") == PLAN == cap["plan"] == dec["plan"]
          and cap["inputs"] == dec["inputs"] == INPUTS and cap["mode"] == "train"
          and dec["capture"] == digest(capture/"seal.json"), "run lineage")
    check(design["donors"] == "q4" and design["code"] == cap["code"]["mq91_inputs"]
          and all(digest(scripts/(k+".py")) == v for k, v in cap["code"].items())
          and dec["code"] == digest(scripts/"mq91_decode.py"), "implementation revision")
    metrics = cap["metrics"]
    check(metrics["seed"] == SEED and metrics["model"] == REV and cap["pilot"]
          and 0 <= metrics["pilot_max"] <= .25, "model and pilot")
    return metrics


@lru_cache(maxsize=2)
def multiplicities(g):
    draws = np.random.default_rng(SEED).integers(g, size=(10000, g))
    weights = np.zeros(draws.shape, dtype=np.int16)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights


def grouped(values, keys):
    """Reweight whole components by sampled multiplicity, including unequal sizes."""
    check(len(values) == len(keys), "grouped support")
    if not len(keys):
        return dict(n=0, groups=0, pp=None, ci=None, lower_positive=False)
    names = sorted(set(keys))
    sizes = Counter(keys)
    totals = Counter()
    for label, x in zip(keys, values):
        totals[label] += int(x)
    sums = np.array([totals[k] for k in names])
    counts = np.array([sizes[k] for k in names])
    g = len(names)
    weights = multiplicities(g)
    rates = (100*(weights @ sums))/(weights @ counts)
    low, high = np.percentile(rates, [2.5, 97.5])
    net = int(sum(values))
    return dict(n=len(values), groups=g, net=net, pp=round((net/len(values))*100, 4),
                ci=[round(float(v), 4) for v in (low, high)], lower_positive=bool(g > 1 and low > 0),
                min_drop_net=min(net-int(x) for x in sums))


def comparison(pred, truth, keys, a, b):
    cells = Counter()
    difference = []
    for row, y in zip(pred, truth, strict=True):
        left, right = int(row[a] == y), int(row[b] == y)
        cells[left, right] += 1
        difference.append(left-right)
    return dict(grouped(difference, keys), correct=cells[1, 0]+cells[1, 1],
                reference=cells[0, 1]+cells[1, 1], gain=cells[1, 0], harm=cells[0, 1],
                wrong_together=cells[0, 0], ties=sum(row[a] == 0 for row in pred))


def interaction(pred, truth, keys, prefix):
    cols = [prefix+s for s in ("Q", "W", "Qm", "Wm")]
    values = np.asarray([[r[k] for k in cols] for r in pred], dtype=int).reshape(-1, 4)
    hits = (values == np.asarray(truth)[:, None]).astype(int)
    result = dict(correct=hits.sum(0).tolist(), ties=np.count_nonzero(values == 0, axis=0).tolist())
    vectors = dict(placement=[1, 0, -1, 0], placement_wrong=[0, 1, 0, -1],
                   question=[1, -1, 0, 0], question_moved=[0, 0, 1, -1],
                   interaction=[1, -1, -1, 1])
    for name, signs in vectors.items():
        result[name] = grouped(hits @ signs, keys)
    return result, hits @ vectors["interaction"]


def reconstruct(rows, pred, votes, costs, y, summary):
    masks = dict(all=[], pair=[], main=[], EN_equal=[])
    parts = ("hand", "foot", "leg")
    sub = dict(up=[], down=[], equal_questions=[])
    for p in parts:
        masks[p], sub[p], sub["without_"+p] = [], [], []
    for i, (r, c) in enumerate(zip(rows, costs, strict=True)):
        masks["all"].append(i)
        masks[r["part"]].append(i)
        if r["xy"]:
            masks["pair"].append(i)
            if c["EQ"] == c["NQ"]:
                masks["EN_equal"].append(i)
        if active(r):
            masks["main"].append(i)
            sub["up" if r["dy"] < 0 else "down"].append(i)
            if c["LQ"] == c["LW"]:
                sub["equal_questions"].append(i)
            for p in parts:
                sub[p if p == r["part"] else "without_"+p].append(i)

    def select(ids):
        return ([pred[i] for i in ids], [y[i] for i in ids], [rows[i]["linked"] for i in ids])

    panels = {}
    pairs = ("L_D", "E_D", "N_D", "E_L", "N_L", "E_N", "L_fixed")
    for name, ids in masks.items():
        sample = select(ids)
        comparisons = {}
        for label in pairs:
            a, b = label.split("_")
            comparisons[label] = comparison(*sample, a+"Q", b+"Q" if b in ("L", "N") else b)
        check(comparisons == summary["panels"][name], "comparisons "+name)
        panels[name] = comparisons

    def factorial(ids):
        sample = select(ids)
        l, a = interaction(*sample, "L")
        e, b = interaction(*sample, "E")
        return dict(L=l, E=e, E_minus_L=grouped(b-a, sample[2]))

    primary = factorial(masks["main"])
    check(primary == summary["primary"], "main factorial effects")
    for key, ids in sub.items():
        check(factorial(ids) == summary["subsets"][key], "factorial subset "+key)
    for k in DIRECT:
        items = [(votes[i][k], y[i]) for i in masks["pair"]]
        checked = dict(n=len(items), agree=sum(a == b for (a, b), _ in items),
                       both_correct=sum(a == b == t for (a, b), t in items),
                       both_wrong=sum(a != t and b != t for (a, b), t in items),
                       abstaining=sum(0 in v for v, _ in items))
        check(checked == summary["swaps"][k], "swap votes "+k)

    # Common donor counts are recoverable here. The historical intervals use a
    # separate union graph and are outside this six-path replay.
    same = [i for i, r in enumerate(rows) if r["common"]]
    old = summary["identical"]["internvl"]
    data, target, _ = select(same)
    for j, k in enumerate(("LQ", "LW", "LQm", "LWm")):
        check(sum(r[k] == t for r, t in zip(data, target)) == old["correct"][j]
              and sum(r[k] == 0 for r in data) == old["ties"][j], "shared donor counts")
    positive = primary["L"]["interaction"]["lower_positive"]
    direct = panels["all"]["L_D"]["gain"] > panels["all"]["L_D"]["harm"]
    explicit = panels["all"]["E_D"]["correct"] >= panels["all"]["L_D"]["correct"]
    flags = dict(positive_interaction=positive, beats_direct=direct,
                 explicit_matches_or_better=explicit, keep_hypothesis=positive and direct)
    check(flags == summary["gates"], "hypothesis decision")
    return flags, len(masks)*len(pairs)+(1+len(sub))*11


def run(base, inputs, capture, decode, score, out):
    metrics = verify_seals(inputs, capture, decode)
    meta = plan(base)
    rows = load(inputs/"rows.json")
    sizes = verify_design(meta, rows, load(inputs/"coverage.json"))
    pred, votes, costs = verify_log(rows, capture, decode, metrics)
    stats = load(score/"summary.json")
    spec = Path(__file__).resolve().parents[1]/"reports/mq91_internvl/verification.md"
    check(stats["plan"] == PLAN and stats["seed"] == SEED and stats["audit"] == AUDIT == digest(spec)
          and stats["decoded"] == digest(decode/"seal.json"), "score binding")
    # Training answers are indexed by MQ16 id, never by donor or capture position.
    bank = labels(meta[1], ("hand",)) + labels(meta[1], LOWER)
    y = [int(bank[r["i"]]) for r in rows]
    check(set(y) == {-1, 1}, "answer domain")
    flags, intervals = reconstruct(rows, pred, votes, costs, y, stats)
    report = dict(verified=True, coverage=sizes, predictions=sum(map(len, pred)),
                  swap_votes=2*sum(map(len, votes)), intervals=intervals, gates=flags,
                  summary_sha256=digest(score/"summary.json"))
    dump(out, report)
    print("MQ91 independent audit", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=6, type=Path)
    run(*parser.parse_args().paths)
