"""Recompute MQ63 via a four-term basis and matched resampling.

python -B scripts/mq63_verify.py BASE MQ61 MQ62 ROOT Q4 Q8 NEW.json
Reads sealed scores and private captures. Fails on decision or statistic mismatch.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import DATA, decode, plan
from mq61_score import array

NAMES = ("F", "R", "L", "U", "T", "V", "C", "E")
BASIS = np.array([[1, -1, -1, 1], [1, -1, 1, -1], [1, 1, 1, 1], [1, 1, -1, -1]])


def sign(x):
    return np.where(np.abs(x) > 1e-12, np.sign(x), 0)


def rederive(scores, odd):
    z = np.array(scores)[:, 6:]
    v = np.exp(z-z.max(1, keepdims=True))
    ratio = np.log(v[:, 2:].sum(1)/v[:, :2].sum(1))
    if len(ratio) == 2:
        return np.repeat(ratio @ [0.5, -0.5], 8), None
    a, b, c, e = BASIS @ ratio / 4
    s = 1-2*int(odd)
    return np.array([a+b, a-b, a+e, a-e, a+s*e, a-s*e, a+s*c, a]), [a, b, c, e]


def ci(g, y, p, ref, expected):
    keys = sorted(set(g))
    picks = np.random.default_rng(20261226).choice(len(keys), size=(10000, len(keys)))
    den = np.array([sum(g == k) for k in keys])[picks].sum(1)
    for k, rec in expected.items():
        delta = (p[ref] == y).astype(int)-(p[k] == y)
        num = np.array([delta[g == t].sum() for t in keys])[picks].sum(1)
        np.testing.assert_allclose(np.quantile(100*num/den, [.025, .975]), rec["ci"], atol=1e-10)
        require(rec["gained"] == sum(delta == 1) and rec["hurt"] == sum(delta == -1) and
                rec["changed"] == sum(p[ref] != p[k]) and rec["groups"] == len(keys), "paired")
        np.testing.assert_allclose(rec["pp"], delta.sum()*100/len(y))
    return len(expected)


def auc(z, t):
    """Rank sum with exact midranks."""
    order = np.sort(z)
    ranks = (np.searchsorted(order, z)+np.searchsorted(order, z, side="right")+1)/2
    pos = t == 1
    n = pos.sum()
    return (ranks[pos].sum()-n*(n+1)/2)/(n*(len(z)-n))


def same_question(src, idx, y, p, rec):
    for change, label in enumerate(("keep", "change")):
        pairs = {}
        for j in range(len(src)):
            for i in range(j):
                if (src[i]["question"] == src[j]["question"] and src[i]["options"] == src[j]["options"]
                        and idx[i]["group"] != idx[j]["group"] and (y[i] != y[j]) == change):
                    pairs.setdefault(src[i]["question"], []).append((i, j))
        target = rec[label]
        require(len(pairs) == target["prompts"] and sum(map(len, pairs.values())) == target["pairs"],
                "same prompt")
        for arm in p:
            ok = p[arm] == y
            scores = [[ok[i] and ok[j] for i, j in q] for q in pairs.values()]
            require(sum(map(sum, scores)) == target["both"][arm]["raw"], "pair count")
            np.testing.assert_allclose(np.mean(list(map(np.mean, scores))), target["both"][arm]["macro"])


def run(base, prior, direct, root, q4, q8, out):
    seal = load(root/"score/seal.json")
    verify(root/"score", {"results.json": seal["results"]})
    verify(root/"predictions", {"seal.json": seal["predictions"]})
    s = load(root/"predictions/seal.json")
    verify(root/"predictions", s["files"])
    report = load(root/"score/results.json")
    td = array(prior/"input/target.npz")
    public, index = plan(base)[:2]
    src, idx = [[d[i] for i in td["ids"]] for d in (public, index)]
    with (DATA/"train_gold.jsonl").open("rb") as stream:
        gold = decode(stream, {r["id"] for r in idx})
    y = np.array([gold[t["id"]] for t in idx])
    h, state, g = td["h"], td["state"], td["cluster"]
    dual = h != 0
    jobs = load(root/"views/jobs.json")
    eligible = np.zeros(len(y), bool)
    eligible[dual] = [r["reflect"] for r in jobs]
    filters = dict(all=np.ones_like(dual), pair=dual, single=abs(state) == 1,
                   rest=np.isin(state, (0, 2)), eligible=eligible, flagged=dual & ~eligible,
                   usual=h == -1, rare=h == 1, screen_left=y == -h, screen_right=y == h,
                   body_left=y == -1, body_right=y == 1)
    result = {}
    for key, cap in zip(("q4", "q8"), (q4, q8)):
        verify(cap, {"seal.json": s["captures"][key]})
        verify(cap, load(cap/"seal.json")["files"])
        rec = report["models"][key]
        raw, basis = [], []
        for job, row, j in zip(jobs, read(cap/"scores.jsonl"), np.flatnonzero(dual), strict=True):
            require(job["sha"] == src[j]["sha"], "photo order")
            vals, params = rederive(row["scores"], int(src[j]["sha"], 16) & 1)
            raw.append(vals)
            if params:
                basis.append(params)
        for b, name in zip(np.array(basis).T, ("action", "location", "palette", "view"), strict=True):
            for t, v in (("mean", b.mean()), ("absolute", abs(b).mean())):
                np.testing.assert_allclose(rec["components"][name][t], v, atol=1e-12)
        orig = array(direct/"predictions"/(key+"_high.npz"))
        side = array(root/"predictions"/(key+"_side.npz"))
        action = array(root/"predictions"/(key+"_action.npz"))
        p = {arm: orig[arm] for arm in ("B", "D", "K")}
        p["old"] = np.where(dual, array(prior/"fit"/(key+"_target.npz"))["F"], p["B"])
        for name, z in zip(NAMES, np.array(raw).T, strict=True):
            np.testing.assert_allclose(z, action[name], rtol=0, atol=1e-12)
            x = p["D"].copy()
            x[state == -1] = -1
            x[state == 1] = 1
            x[dual] = sign(z*h[dual])
            np.testing.assert_array_equal(x, side[name])
            p[name] = x
        total = ci(g, y, p, "F", rec["baseline_minus"])
        for part, mask in filters.items():
            counts = rec["counts"][part]
            require(sum(mask) == counts["n"], "group size")
            for name, x in p.items():
                require(sum((x == y) & mask) == counts[name]["correct"] and
                        sum((x == 0) & mask) == counts[name]["unanswered"], "accuracy")
            if part in rec["gaps"]:
                total += ci(g[mask], y[mask], {t: x[mask] for t, x in p.items()}, "T", rec["gaps"][part])
            if part in rec["ranking"]:
                for name in NAMES:
                    z = action[name][mask[dual]]
                    score = rec["ranking"][part][name]
                    np.testing.assert_allclose(auc(z, (y*h)[mask]), score["auc"])
                    require(sum(sign(z) == 1) == score["choose_right"], "screen position")
        same_question(src, idx, y, p, rec["same_text"])
        result[key] = dict(decisions=len(NAMES)*len(y), intervals=total, rank_checks=len(NAMES)*4,
                           counts=len(filters)*len(p), components=len(basis),
                           same_question=len(p)*2)
        print(key, result[key])
    dump(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "direct", "root", "q4", "q8", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
