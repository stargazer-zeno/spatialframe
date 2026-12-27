"""Second calculation from raw MQ92 training logits using scalar scores and SVD.

python -B scripts/mq92_check.py BASE MQ91 CAPTURE DECODE SCORE NEW_JSON
Checks the new treatment ledger, geometry, primary gates and held-out readouts.
Does not rerun the vision encoder or establish independent human ground truth.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, IMAGES
from mq30_data import plan, labels, LOWER
from mq77_inputs import seal, load
from mq77_policy import require
from mq91_views import layout

PREVIOUS = "99def0275e77b0c4c2a218df3b8f3e11b91a5ca00ebc59682979aa682f344946"
DESIGN = "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64"


def grid(r, dy=0):
    w, h = r["photo"]["size"]
    a, b = layout((w, h))
    order = np.arange(a*b*256).reshape(b, a, 16, 16).transpose(0, 2, 1, 3).reshape(16*b, 16*a)
    windows = []
    for x, y in r["xy"]:
        left = int(np.clip((x+.5)*a*16/w, 1, a*16-2))-1
        top = int(np.clip((y+dy+.5)*b*16/h, 1, b*16-2))-1
        windows.append(order[top:top+3, left:left+3].ravel().tolist())
    return windows


def verify_geometry(r, a, eligible):
    from mq92_slots import grids
    p = grid(r)
    t = grid(r, r["dy"]) if eligible else []
    require((p, t) == grids(r), "address")
    cross = any(max(g)//256 != min(g)//256 for g in p)
    require(a["geom"] == dict(overlap=18-len(set(p[0]+p[1])), cross=cross,
                              moved_overlap=len(set(sum(p, [])) & set(sum(t, []))) if t else None,
                              moved_self=any(len(set(l+h)) < 18 for l, h in zip(p, t)) if t else None),
            "region summary")


def scalar(z):
    def joint(i):
        return math.log(math.exp(z[i])+math.exp(z[i+1]))
    return joint(8)-joint(6)


def answer(x):
    return int(x > 1e-12)-int(x < -1e-12)


def replay(rows, past, captures, predicted):
    ix, events, calls, values, tokens = 0, 0, 0, [], 0
    for j, (r, a, b) in enumerate(zip(rows, predicted, past, strict=True)):
        require(a["i"] == b["i"] == r["i"], "identifier")
        require(all(a["pred"][k] == b["pred"][old] for k, old in zip("DEL", ["D", "EQ", "LQ"])),
                "reference")
        if not r["xy"]:
            require(set(a["pred"].values()) == {b["pred"]["D"]} and not a["lengths"], "fallback")
            continue
        require(digest(IMAGES/"images"/r["photo"]["name"]) == r["photo"]["sha"], "photo")
        extended = bool(r["dy"] and r["donor"] is not None)
        verify_geometry(r, a, extended)
        cap = captures[ix]
        ix += 1
        arms = "CXMRG"+("TWJK" if extended else "")
        require(cap["j"] == j and cap["i"] == r["i"] and cap["keys"] == [k for k in arms for _ in range(2)],
                "treatments")
        require(len(cap["tokens"]) == len(cap["logits"]) == 2*len(arms), "counts")
        tokens += sum(cap["tokens"])
        scores = dict(E=sum(b["strength"]["EQ"])/2)
        for index, k in enumerate(arms):
            z0, z1 = cap["logits"][2*index:2*index+2]
            s = [r["h"]*scalar(z0), -r["h"]*scalar(z1)]
            require(max(abs(u-v) for u, v in zip(s, a["strength"][k], strict=True)) < 1e-10, "precision")
            scores[k] = sum(s)/2
            require(answer(scores[k]) == a["pred"][k], "winner")
            require(a["lengths"][k] == cap["tokens"][2*index:2*index+2] ==
                    a["lengths"]["W" if k in "WJK" else "C"], "budget")
            events += 1
            calls += 2
        values.append(scores)
    require(len(captures) == ix == 435 and calls == 7542, "coverage")
    return dict(pairs=ix, decisions=events, logical_inputs=calls, tokens=tokens), values


def recount(diff, groups, ref):
    ids = sorted(set(groups))
    totals = np.asarray([[int(sum(diff[groups == i])), int(sum(groups == i))] for i in ids])
    sums = np.zeros((10000, 2), dtype=np.int64)
    rand = np.random.default_rng(20261227)
    for start in range(0, 10000, 250):
        take = rand.choice(len(ids), size=(250, len(ids)), replace=True)
        sums[start:start+250] = totals[take].sum(1)
    lo, hi = np.quantile(100*sums[:, 0]/sums[:, 1], [.025, .975])
    require(ref["groups"] == len(ids) and len(diff) == ref["n"] and ref["net"] == sum(diff)
            and abs(ref["pp"]-100*diff.mean()) <= .000051 and (lo > 0) == ref["lower_positive"]
            and max(abs(x-y) for x, y in zip(ref["ci"], [lo, hi])) <= .000051, "paired interval")
    return lo > 0


def refit(scores, rows, y, record, out, group):
    fold = np.array([r["fold"] for r in rows])
    limbs = np.array([r["part"] for r in rows])
    cols = {k: np.array([a[k] for a in scores]) for k in "ECXMRG"}
    cols["S"] = np.zeros_like(cols["X"])
    for i in range(len(rows)):
        block = np.flatnonzero((fold == fold[i]) & (limbs == limbs[i])).tolist()
        cols["S"][i] = cols["X"][block[block.index(i)-1]]
    require(set(record["held"]) == {"E", "EC", "ECX", "ECM", "ECG", "ECR", "ECS"}, "comparators")
    correct, err = {}, []
    for key, saved in record["held"].items():
        x = np.array([cols[c] for c in key]).T
        pred = np.full(len(y), np.nan)
        for f in range(4):
            test = fold == f
            mu, dev = x[~test].mean(0), x[~test].std(0)
            dev[dev < 1e-12] = 1.
            z = (x-mu)/dev
            u, s, v = np.linalg.svd(z[~test], full_matrices=False)
            avg = y[~test].mean()
            w = v.T @ ((s/(1.+s**2))*(u.T @ (y[~test]-avg)))
            pred[test] = avg+z[test] @ w
        err.append(float(max(abs(pred-np.asarray(saved)))))
        require(err[-1] < 1e-9 and list(map(answer, pred)) == list(map(answer, saved)), "refit")
        correct[key] = (np.array(list(map(answer, pred))) == y).astype(int)
        require(correct[key].sum() == out["models"][key]["pair"], "fold accuracy")
    checks = [recount(correct["ECX"]-hit, group, out["paired_ECX_minus"][k])
              for k, hit in correct.items() if k != "ECX"]
    require(all(checks) == out["all_lower_positive"], "learning rule")
    return dict(max_abs=max(err), decisions=len(err)*len(y), fits=4*len(err), comparisons=len(checks))


def run(base, history, capture, decode, score, out):
    stats = load(score/"summary.json")
    meta = seal(decode, stats["decisions"])
    seal(capture, meta["capture"])
    seal(history/"inputs", DESIGN)
    seal(history/"decode", PREVIOUS)
    rows = load(history/"inputs/rows.json")
    past, a = load(history/"decode/decisions.json"), load(decode/"decisions.json")
    raw = [json.loads(line) for line in (capture/"raw.jsonl").read_bytes().splitlines()]
    checked, scores = replay(rows, past, raw, a)
    require(checked["tokens"] == load(decode/"cost.json")["run"]["tokens"], "total tokens")
    idx = plan(base)[1]
    gold = labels(idx, ("hand",))+labels(idx, LOWER)
    y = np.array([gold[r["i"]] for r in rows])
    groups = np.array([r["linked"] for r in rows])
    pair = np.array([bool(r["xy"]) for r in rows])
    use = np.array(["T" in ans["pred"] for ans in a])
    nofoot = use & np.array([r["part"] != "foot" for r in rows])
    hit = {k: np.array([int(ans["pred"].get(k) == t) for ans, t in zip(a, y)]) for k in "CEXMRGDTWJKL"}
    verified = 0
    for panel, mask in (("all", np.ones(len(rows), bool)), ("pairs", pair), ("eligible", use)):
        for k in "ELDXMRG":
            ref = stats["panels"][panel]["C_"+k]
            require(hit["C"][mask].sum() == ref["correct"] and hit[k][mask].sum() == ref["reference"],
                    "point estimate")
            recount((hit["C"]-hit[k])[mask], groups[mask], ref)
            verified += 1
    e = hit["C"]-hit["E"]
    bind = hit["C"]-hit["X"]-hit["W"]+hit["J"]
    b = recount(bind[use], groups[use], stats["main"]["binding"]["interaction"])
    recount((hit["C"]-hit["T"]-hit["W"]+hit["K"])[use], groups[use], stats["main"]["shift"]["interaction"])
    ok = all([b, stats["panels"]["all"]["C_E"]["lower_positive"], sum(bind[nofoot]) > 0,
              sum(e[nofoot]) > 0, sum((hit["C"]-hit["T"])[use]) > 0] +
             [sum((hit["C"]-hit[k])[pair]) > 0 for k in "XMGR"])
    fitted = refit(scores, [r for r in rows if r["xy"]], y[pair], load(score/"folds.json"),
                   stats["training"], groups[pair])
    require(stats["gates"]["keep"] == ok and stats["gates"]["learn_swap"] ==
            (ok and stats["training"]["all_lower_positive"]), "gates")
    require(not out.exists(), "output exists")
    result = dict(**checked, intervals=verified+2+fitted["comparisons"], training=fitted,
                  primary=int(use.sum()), keep=ok, fallback=int((~pair).sum()))
    dump(out, result)
    print(out.resolve(), result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in "base history capture decode score out".split():
        ap.add_argument(key, type=Path)
    run(**vars(ap.parse_args()))
