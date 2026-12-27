"""Reconstruct MQ73 from raw logits, MQ72 measurements and MQ69 observations.

python -B scripts/mq73_verify.py BASE MQ61 MQ69 MQ72 CAPTURE NEW
Checks all actions, visual budget, answer counts and paired intervals after scoring.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest, read
from mq16_fit import load, require
from mq61_score import array
from mq69_score import truth
from mq73_blind import MENU, SEED
from mq73_deploy import sealed


def pick(code, measurements, strict=False):
    cols = dict(up=1, down=-1, bent=2, straight=-2, raised_heel=3, face=4, waist=5, knee=6)
    if code not in cols:
        return 0
    j = abs(cols[code])-1
    a, b = measurements[:, j]
    if not np.isfinite(a+b) or abs(a-b) <= 1e-12:
        return 0
    if strict and abs(a-b) < [.035, 10., .15, .035, .035, .035][j]:
        return 0
    return 1 if (b-a)*cols[code] > 0 else -1


def reconstruct(bank, root, folder):
    texts = sorted(set(bank["text"]))
    export = [texts[i] for i in np.random.default_rng(SEED).permutation(len(texts))]
    require(export == load(root/"blind/questions.json"), "order")
    logits = [row for chunk in read(folder/"raw.jsonl") for row in chunk["logits"]]
    winners = {q: a.index(max(a)) for q, a in zip(export, logits, strict=True)}
    selected = [winners[t] for t in bank["text"]]
    code = [MENU[k][1] if MENU[k][0] == p else "reject"
            for k, p in zip(selected, bank["part"], strict=True)]
    def choose(names, margin=False):
        return np.array([pick(c, x, margin) for c, x in zip(names, bank["tools"], strict=True)])
    base = choose(code)
    alt = code.copy()
    rng = np.random.default_rng(SEED)
    for name in ("hand", "foot", "leg"):
        i = [j for j, p in enumerate(bank["part"]) if p == name and base[j]]
        rng.shuffle(i)
        for m, j in enumerate(i):
            alt[j] = code[i[m-1]]
    out = dict(L=base, M=choose(code, True), S=choose(alt)*(base != 0))
    observed = array(root/"predictions/programs.npz")
    for k, v in dict(out, code=code, shuffled=alt, selected=selected).items():
        np.testing.assert_array_equal(v, observed[k])
    return out


def replay(src, fixed, out):
    h = src["h"]
    pair = np.flatnonzero(h)
    def sign(x):
        return np.where(abs(x) > 1e-12, np.sign(x), 0.)
    u = src["screen"][pair, src["j"][pair]]
    tie = np.random.default_rng(SEED).random(len(pair))
    swap = pair[np.lexsort((tie, abs(u)))[:325]]
    raw = sign(src["direct"].mean(1))
    first = src["single"].copy()
    fallback = (first == 0) & (h == 0)
    first[fallback] = raw[fallback]
    first[pair] = sign(u)*h[pair]
    full = first.copy()
    full[pair] = sign(src["screen"][pair].mean(1))*h[pair]
    r = first.copy()
    r[swap] = full[swap]
    cost = len(pair)+2*int(sum(fallback))
    d = dict(R=r, D=raw, F=full)
    for k, v in dict(out, P=fixed["P"], guard=fixed["M"]).items():
        d[k] = np.where(v, h*v, r)
    return d, dict(D=2*len(h), F=cost+len(pair), R=cost+len(swap)), first


def intervals(d, rec, group, y):
    names = list(rec["gaps"])
    g, ix = np.unique(group, return_inverse=True)
    n = len(g)
    w = np.random.default_rng(20261227).multinomial(n, [1/n]*n, size=10000)
    delta = []
    for key in names:
        a, b = ("M", "R") if key == "M_vs_R" else ("L", key)
        delta.append((d[a] == y)*1.-(d[b] == y))
    blocks = []
    for u in np.array_split(w, 50):
        f = u[:, ix]
        blocks.append(np.einsum("ij,kj->ik", f, np.array(delta))/f.sum(1)[:, None])
    ci = np.percentile(100*np.concatenate(blocks), [2.5, 97.5], axis=0).T
    np.testing.assert_allclose(ci, [rec["gaps"][k]["ci"] for k in names], atol=1e-10)
    return len(names)


def run(base, prior, mq69, old, folder, root):
    sealed(old, folder, root)
    z = load(root/"score/results.json")
    require(z["predictions"] == digest(root/"predictions/seal.json"), "scores")
    bank = array(old/"observe/bank.npz")
    fixed = array(old/"predictions/programs.npz")
    out = reconstruct(bank, root, folder)
    _, info = truth(base, prior, mq69)
    y, group = info["mirror"][:2]
    counts = ci = 0
    repairs = []
    for k in ("q4", "q8"):
        src = array(mq69/"data"/f"{k}_mirror.npz")
        d, costs, first = replay(src, fixed, out)
        seen = array(root/"predictions"/(k+".npz"))
        rec = z["models"][k]
        for key, v in d.items():
            np.testing.assert_array_equal(seen[key], v)
            counts += len(v)
            r = rec["arms"][key]
            require(r["correct"] == sum(v == y) and r["inputs"] == costs.get(key, costs["R"]),
                    "answers and cost")
        ci += intervals(d, rec, group, y)
        wrong = (first != y) & (d["F"] != y) & (src["h"] != 0)
        right = (first == y) & (d["F"] == y) & (src["h"] != 0)
        masks = dict(both_wrong=wrong, both_right=right, saved=wrong & (d["L"] == y),
                     spoiled=right & (d["L"] != y))
        for name, m in masks.items():
            require(sum(m) == rec["breakdown"]["all"][name], "paired repair")
        repairs.append(masks)
    report = dict(decisions=counts, intervals=ci, programs=sum(map(len, out.values())),
                  shared={k: int(sum(repairs[0][k] & repairs[1][k])) for k in repairs[0]})
    require(not (root/"verify.json").exists(), "existing audit")
    dump(root/"verify.json", report)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "prior", "mq69", "old", "folder", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
