"""Rebuild MQ93 geometry, kernels, scores and main intervals by a second path.

python -B scripts/mq93_check.py BASE MQ69 MQ72 SOURCE FIT SCORE OUT_JSON
Checks are performed on the same fixed data, not independent human evidence.
"""
import argparse
import re
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq30_data import plan, labels, LOWER
from mq61_score import array
from mq77_inputs import seal
from mq93_fit import INPUT, MODELS
from mq93_prepare import PREV


def text_kernel(questions):
    """Enumerate intersections directly, not via postings."""
    def parse(q):
        words = re.sub(r"[^a-z0-9]+", " ", q.lower()).split()
        s = " ".join(words)
        return (set(words).union({" ".join(x) for x in zip(words, words[1:])}),
                {s[i:j] for i in range(len(s)) for j in range(i+3, min(i+5, len(s))+1)})
    a = [parse(q) for q in questions]
    k = np.empty((len(a), len(a)))
    for j, x in enumerate(a):
        for i in range(j+1):
            k[i, j] = k[j, i] = .5*sum(len(l & r)/(len(l)*len(r))**.5 for l, r in zip(a[i], x))
    return k


def linear(train, cross, y, action=None):
    """Solve the joint saddle-point system instead of the profiled equations."""
    k = train+np.eye(len(train))
    if action is None:
        return cross @ np.linalg.solve(k, y)
    m, t = action
    block = np.block([[k, m[:, None]], [m[None], np.zeros((1, 1))]])
    w = np.linalg.solve(block, np.r_[y, 0.])
    return cross @ w[:-1]+t*w[-1]


def compare_interval(values, group, ref):
    labels = np.unique(group)
    sums = np.array([[values[group == k].sum(), (group == k).sum()] for k in labels])
    rng = np.random.default_rng(20261227)
    totals = []
    for _ in range(25):
        take = rng.choice(len(labels), (400, len(labels)))
        totals.extend(sums[take].sum(1))
    delta, n = np.asarray(totals).T
    ci = np.quantile(100*delta/n, [.025, .975])
    require(abs(ref["pp"]-100*np.mean(values)) <= .000051
            and np.max(abs(ci-np.asarray(ref["ci"]))) <= .000051
            and (ci[0] > 0) == ref["lower_positive"]
            and ref["net"] == values.sum() and ref["groups"] == len(labels), "interval")
    return bool(ci[0] > 0)


def paid(archive, policy, p):
    first = archive["j"][p]
    u = archive["screen"][p, first].astype(float)
    # The frozen batch ranks all 435. No fold-specific reallocation.
    tie = np.random.default_rng(20261227).random(len(p))
    order = sorted(range(len(p)), key=lambda i: (abs(u[i]), tie[i]))
    chosen = np.array(order[:325])
    np.testing.assert_array_equal(np.sort(p[chosen]), np.flatnonzero(policy["R_calls"][:, 1]))
    u[chosen] = (u[chosen]+archive["screen"][p[chosen], 1-first[chosen]])/2
    np.testing.assert_array_equal(np.sign(u)*archive["h"][p], policy["R"][p])
    return u


def second_fit(key, b, z, m, full, q, alt, p, saved, pred, y, out, public, base):
    h = b["h"][p]
    group, folds, limbs = [b[k][p] for k in ("group", "fold", "part")]
    perm = saved["order"]
    require(sorted(perm) == list(range(len(p))) and (folds[perm] == folds).all() and
            (limbs[perm] == limbs).all() and (group[perm] != group).all()
            and (b["norm"][p][perm] != b["norm"][p]).all(), "control")
    ids = b["ids"][p]
    canonical = {}
    for i in ids:
        if public[i]["options"] == ["A. Left", "B. Right"]:
            canonical.setdefault(public[i]["question"], i)
    take = np.array([canonical.get(public[i]["question"], -1) for i in ids])
    np.testing.assert_array_equal(saved["take"], take)
    cache = np.load(base/MODELS[key]/"states.npy", mmap_mode="r", allow_pickle=False)
    vectors = cache[3, take.clip(min=0), -1].astype(float)
    gram = z @ z.T
    changed = q[perm][:, perm]
    kernels = dict(I=gram*q, S=gram*changed, B=gram, G=gram, A=q+gram, Q=q, U=gram*q)
    values = {k: m.copy() for k in "ISBGAQUVOTFZ"}
    count = 0
    for f in range(4):
        keep = (folds != f) & (take >= 0)
        v = vectors-vectors[keep].mean(0)
        v = v/np.sqrt((v*v).sum(1, keepdims=True))
        deep = v @ v.T
        for k, kernel in dict(**kernels, V=deep*gram, O=deep).items():
            mask = (take >= 0) if k in "VO" else np.ones(len(p), bool)
            train, test = mask & (folds != f), mask & (folds == f)
            args = None if k in "GQUO" else (m[train], m[test])
            a = kernel[train][:, train]
            values[k][test] = linear(a, kernel[test][:, train], y[p[train]], args)
            count += 1
            if k == "I":
                values["F"][test] = -values[k][test]*h[test]
                cross = q[perm[test]][:, train]*gram[test][:, train]
                values["T"][test] = linear(a, cross, y[p[train]], args)
        values["Z"][(folds == f) & (take >= 0)] = y[p[keep]].mean()
    err = 0.
    for k, score in values.items():
        err = max(err, float(np.max(abs(saved[k]-score))))
        decoded = full["R"].copy()
        decoded[p] = np.where(abs(score) <= 1e-12, 0, np.sign(score))
        np.testing.assert_array_equal(pred[k], decoded)
    require(err < 1e-8, "refit precision")
    for k in ("M", "R"):
        np.testing.assert_array_equal(full[k], pred[k])
    require(set(pred) == set(values) | {"M", "R"}, "model outputs")
    report = out["panels"]["all"]
    for k in pred:
        require(int((pred[k] == y).sum()) == report["correct"][k], "score")
    passes = []
    for k in ("M", "S"):
        diff = (pred["I"] == y).astype(int)-(pred[k] == y).astype(int)
        above = compare_interval(diff, b["group"], out["I_minus"]["all"][k])
        rest = diff[~alt].sum() > 0
        limbs_ok = all(diff[b["part"] == a].sum() >= 0 for a in ("hand", "foot", "leg"))
        passes.append(above and rest and limbs_ok)
    require(all(passes) == out["gates"]["keep"], "decision")
    return dict(solves=count, predictions=len(y)*len(pred), max_abs=err, pass_gate=all(passes),
                intervals=2)


def run(base, old, prior, source, fit, score, out):
    seal(source, INPUT)
    seal(prior/"predictions", PREV)
    summary = load(score/"summary.json")
    seal(fit, summary["fitted"])
    public, idx, _, _ = plan(base)
    b = array(source/"bank.npz")
    orig = array(prior/"observe/bank.npz")
    prog = array(prior/"predictions/programs.npz")
    high = ((prog["code"] == "up") | (prog["code"] == "raised_heel")) & (prog["P"] != 0)
    np.testing.assert_array_equal(high, b["hot"])
    ids = array(old/"data/meta.npz")["ids"]
    np.testing.assert_array_equal(ids, b["ids"])
    p = np.flatnonzero(orig["h"])
    h = orig["h"][p]
    raw = orig["tools"][p]
    unit = [.035, 10., .15, .035, .035, .035, .035]
    d = np.zeros((len(p), len(unit)))
    for i, sides in enumerate(raw):
        for col, limit in enumerate(unit):
            gap = float(sides[1, col]-sides[0, col])
            if abs(gap) >= limit:
                d[i, col] = gap
    np.testing.assert_array_equal(d, b["delta"][p])
    disagree = np.array([len(set(np.sign(v[v != 0]))) == 2 for v in d])
    require(int(disagree.sum()) == 264 and len(set(b["group"][p[disagree]])) == 231, "blind count")
    q = text_kernel([public[i]["question"] for i in ids[p]])
    z = np.tanh((d/unit)/2)*h[:, None]/np.sqrt(7.)
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[ids]
    audit = {}
    for k in MODELS:
        archive = array(old/"data"/(k+"_mirror.npz"))
        full = array(prior/"predictions"/(k+".npz"))
        u = paid(archive, full, p)
        np.testing.assert_array_equal(u, b[k+"_m"][p])
        m = np.tanh(u/3.)*h
        saved = array(fit/(k+"_fit.npz"))
        pred = array(fit/(k+".npz"))
        audit[k] = second_fit(k, b, z, m, full, q, high, p, saved, pred, y,
                              summary["models"][k], public, base)
        print(k, audit[k], flush=True)
    require(not out.exists() and all(v["pass_gate"] for v in audit.values()) == summary["keep"], "gate")
    dump(out, dict(audit=audit, summary=digest(score/"summary.json"), paired=len(p),
                   opposed=int(disagree.sum()), high=int(high.sum())))
    print(out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in "base old prior source fit score out".split():
        ap.add_argument(key, type=Path)
    run(**vars(ap.parse_args()))
