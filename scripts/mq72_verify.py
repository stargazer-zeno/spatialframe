"""Replay decisions, independent group-count audits and post-hoc sensitivity.

python -B scripts/mq72_verify.py BASE MQ61 MQ69 NEW
Use only after scoring. Writes aggregate verification and matched-pair sensitivity.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require
from mq61_score import array
from mq69_score import truth
from mq72_predict import sealed


def reconstruct(bank, prog):
    """Independent column lookup using frozen rule names, without the text parser."""
    rules = dict(up=1, down=-1, bent=2, straight=-2, raised_heel=3, face=4, waist=5, knee=6)
    def side(i, rule, margin=False):
        if rule not in rules:
            return 0
        col = abs(rules[rule])-1
        a, b = bank["tools"][i, :, col]
        if not np.isfinite(a+b) or abs(b-a) <= 1e-12:
            return 0
        if margin and abs(b-a) < [.035, 10, .15, .035, .035, .035][col]:
            return 0
        return 1 if (b-a)*rules[rule] > 0 else -1
    out = {k: np.zeros(609, int) for k in "PMWHS"}
    for i, rule in enumerate(prog["code"]):
        p = side(i, rule)
        if p:
            out["P"][i] = p
            out["M"][i] = side(i, rule, True)
            out["W"][i] = side(i, "bent" if rule == "up" else "straight" if rule == "down" else "up")
            out["S"][i] = side(i, prog["moved"][i])
            out["H"][i] = side(i, "up")
    for k in out:
        np.testing.assert_array_equal(prog[k], out[k])
    return out


def matching(edges, group, seed):
    """Greedy one-use-per-component matching. No answers or correctness input."""
    chosen, used = [], set()
    for index in np.random.default_rng(seed).permutation(len(edges)):
        i, j = edges[index]
        a, b = group[i], group[j]
        require(a != b, "same component")
        if a not in used and b not in used:
            chosen.append((i, j))
            used.update((a, b))
    return chosen


def pairing(bank, prog, y, ref):
    common = (prog["P"] != 0) & (prog["W"] != 0)
    text = [" ".join(t.lower().split()) for t in bank["text"]]
    group = bank["group"]
    bins = defaultdict(list)
    for i in np.flatnonzero(common):
        bins[text[i]].append(i)
    p, w = [prog[k]*bank["h"] == y for k in ("P", "W")]
    def tally(rows):
        a, b = sum(p[rows]), sum(w[rows])
        if a == len(rows) and 0 < b < len(rows):
            return "support"
        if b == len(rows) and 0 < a < len(rows):
            return "reverse"
        return "neither"
    require(Counter(tally(rows) for rows in bins.values() if len(rows) > 1)
            == ref["strict"], "strict")
    edges = [(i, j) for i, j in combinations(np.flatnonzero(common), 2)
             if group[i] != group[j] and text[i] != text[j] and
             all(a[i] == a[j] for a in (bank["part"], bank["fold"], prog["code"]))]
    require(Counter(tally(list(pair)) for pair in edges) == ref["wide"], "broad")
    runs = []
    first = None
    for seed in range(20261227, 20262227):
        chosen = matching(edges, group, seed)
        require(len({group[i] for pair in chosen for i in pair}) == 2*len(chosen), "reuse")
        c = Counter(tally(list(pair)) for pair in chosen)
        if first is None:
            first = dict(n=len(chosen), counts=dict(c),
                         types=dict(Counter(str(prog["code"][i]) for i, j in chosen)))
        runs.append([len(chosen), c["support"], c["reverse"], c["neither"]])
    values = np.percentile(runs, [0, 50, 100], axis=0).T
    return dict(primary=first, range_by_seed=dict(zip(("n", "support", "reverse", "neither"),
                                                     values.tolist())))


def replay(source, bank, out, d, rec, y):
    h, raw = source["h"], source["direct"]
    pair = np.flatnonzero(h)
    j = source["j"][pair]
    u = source["screen"][pair, j]
    tie = np.random.default_rng(20261227).random(len(pair))
    selected = sorted(range(len(pair)), key=lambda i: (abs(u[i]), tie[i]))[:325]
    swap = pair[selected]
    def choose(x):
        return np.where(abs(x) <= 1e-12, 0., np.sign(x))
    raw_pred = choose(raw.mean(1))
    first = source["single"].copy()
    fallback = (first == 0) & (h == 0)
    first[fallback] = raw_pred[fallback]
    first[pair] = choose(u)*h[pair]
    full = first.copy()
    full[pair] = choose(source["screen"][pair].mean(1))*h[pair]
    r = first.copy()
    r[swap] = full[swap]
    arms = dict(D=raw_pred, F=full, R=r)
    arms.update({k: np.where(a == 0, r, h*a) for k, a in out.items()})
    for k, pred in arms.items():
        calls = np.zeros((609, 3), bool)
        if k == "D":
            calls[:, 2] = True
        else:
            calls[pair, 0] = True
            calls[pair if k == "F" else swap, 1] = True
            calls[fallback, 2] = True
        np.testing.assert_array_equal(calls, d[k+"_calls"])
        np.testing.assert_array_equal(pred, d[k])
        require(int(sum(pred == y)) == rec["arms"][k]["correct"] and
                int(calls.sum()+calls[:, 2].sum()) == rec["arms"][k]["inputs"], "metric")
    both_wrong = (first != y) & (full != y) & (h != 0)
    both_right = (first == y) & (full == y) & (h != 0)
    saved = both_wrong & (arms["P"] == y)
    lost = both_right & (arms["P"] != y)
    require(sum(saved) == rec["breakdown"]["all"]["saved"] and
            sum(lost) == rec["breakdown"]["all"]["spoiled"], "repairs")
    diff = (arms["P"] == y)*1.-(r == y)
    group = bank["group"]
    parts = {str(k): int(sum(diff[bank["part"] != k])) for k in np.unique(bank["part"])}
    totals = [sum(diff[group == k]) for k in np.unique(group)]
    means = [diff[group == k].mean() for k in np.unique(group)]
    removed = diff.sum()-np.array(totals)
    breakdown = dict(omit_part=parts, omit_one_group=[int(removed.min()), int(removed.max())],
                     group_macro_pp=float(np.mean(means)*100))
    return breakdown, dict(both_wrong=both_wrong, both_right=both_right, saved=saved, lost=lost)


def intervals(d, rec, group, y):
    names = list(rec["gaps"])
    g, ix = np.unique(group, return_inverse=True)
    n = len(g)
    w = np.random.default_rng(20261227).multinomial(n, [1/n]*n, size=10000)
    delta = []
    for key in names:
        a, b = ("M", "R") if key == "M_vs_R" else ("P", key)
        delta.append((d[a] == y)*1.-(d[b] == y))
    blocks = []
    for u in np.array_split(w, 50):
        f = u[:, ix]
        blocks.append(np.einsum("ij,kj->ik", f, np.array(delta))/f.sum(1)[:, None])
    ci = np.percentile(100*np.concatenate(blocks), [2.5, 97.5], axis=0).T
    np.testing.assert_allclose(ci, [rec["gaps"][k]["ci"] for k in names], atol=1e-10)
    return len(names)


def run(base, prior, old, root):
    sealed(old, root)
    z = load(root/"score/results.json")
    require(z["predictions"] == digest(root/"predictions/seal.json"), "source")
    bank = array(root/"observe/bank.npz")
    prog = array(root/"predictions/programs.npz")
    out = reconstruct(bank, prog)
    _, info = truth(base, prior, old)
    y, group = info["mirror"][:2]
    pairs = pairing(bank, prog, y, z["evidence"])
    detail, sets, ct, scores = {}, [], 0, 0
    for k in ("q4", "q8"):
        d = array(root/"predictions"/(k+".npz"))
        source = array(old/"data"/f"{k}_mirror.npz")
        detail[k], masks = replay(source, bank, out, d, z["models"][k], y)
        sets.append(masks)
        ct += intervals(d, z["models"][k], group, y)
        scores += sum(len(d[k]) for k in z["models"][k]["arms"])
    overlap = {k: int(sum(sets[0][k] & sets[1][k])) for k in sets[0]}
    report = dict(decisions=scores, intervals=ct, matched=pairs, influence=detail, shared=overlap)
    print(report)
    require(not (root/"verify.json").exists(), "existing verification")
    dump(root/"verify.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
