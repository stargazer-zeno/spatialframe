"""Recompute MQ119 choices, costs and exact distributions by separate paths.

python -B scripts/mq119_audit.py MQ90 MQ118 RUN RESULTS_SHA NEW_JSON
Reads sealed observations and training proxies. Emits aggregate check counts.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_auto import LABELS
from mq90_check import geometry
from mq90_score import LOCKED
from mq114_audit import counts
from mq119_select import VOTES, DINO
from mq119_score import frozen

same = np.testing.assert_array_equal


def independently_choose(r, v):
    hands = r["wrists"]
    w, h = r["size"]
    score = geometry(dict(r, pool=sorted(v["boxes"]), obj=None if v["top"] is None else v["boxes"][0]))
    require(score["state"] == r["state"] and r["boxes"] == v["boxes"] and r["top"] == v["top"],
            "independent route")
    if abs(score["state"]) != 1:
        return "other"
    if any(not (0 <= x < w and 0 <= y < h) for x, y, _ in hands):
        return "outside"
    if hands[0][0] == hands[1][0]:
        return "same_x"
    if v["top"] is None:
        return "score_tie" if v["boxes"] else "no_box"
    # MQ90's audit only returns a vote for paired wrists. Rebuild distances
    # for a single reliable wrist by projecting onto the closed rectangle.
    l, t, right, bottom = v["boxes"][v["top"]]
    distances = []
    for x, y, _ in hands:
        dx, dy = x-min(right, max(l, x)), y-min(bottom, max(t, y))
        distances.append((dx*dx+dy*dy, (x-(l+right)/2)**2+(y-(t+bottom)/2)**2))
    side = int(distances[0] > distances[1])-int(distances[0] < distances[1])
    relation = side*score["state"]
    return {-1: "conflict", 0: "distance_tie", 1: "agree"}[relation]


def check_overlap(box, ref):
    def area(b):
        return max(b[2]-b[0], 0)*max(b[3]-b[1], 0)
    overlap = [f(a, b) for a, b, f in zip(box, ref, (max, max, min, min), strict=True)]
    return 3*area(overlap) >= area(box)+area(ref)


def hit(r, ref):
    if ref["obj"] is None:
        return "unknown"
    matches = [i for i, b in enumerate(r["boxes"]) if check_overlap(b, ref["obj"])]
    if r["top"] in matches:
        return "top"
    return "alternative" if matches else "miss"


def choices(rows, kinds):
    selected = {k: set() for k in "SGFRLBTC"}
    tiers = [-1]*len(rows)
    for p, k in (("source", 8), ("transfer", 19), ("crossed", 3)):
        one = [i for i, r in enumerate(rows) if r["panel"] == p and abs(r["state"]) == 1]
        one.sort(key=lambda i: (rows[i]["wrists"][int(rows[i]["state"] == 1)][2], rows[i]["sha"]))
        valid = [i for i in one if kinds[i] in ("agree", "conflict")]
        for j, i in enumerate(valid):
            tiers[i] = (3*j)//len(valid)
        conflicts = [i for i in valid if kinds[i] == "conflict"]
        n = min(k, len(conflicts))
        for arm, indices in zip("GFRLBTC", (conflicts, valid[:len(conflicts)], conflicts[:n],
                                              valid[:n], conflicts[:n], valid[:n], one[:k]), strict=True):
            selected[arm].update(indices)
    return selected, tiers


def verify_distribution(item, strata, change, pick):
    ways = counts(strata, change, pick)
    obs = int(change[pick].sum())
    total = sum(ways.values())
    mean = sum(x*m for x, m in ways.items())/total
    require({str(k): str(v) for k, v in ways.items()} == item["counts"] and obs == item["actual"]
            and str(total) == item["assignments"] and round(mean, 6) == item["mean"]
            and round(obs-mean, 6) == item["above_mean"]
            and round(sum(m for x, m in ways.items() if x >= obs)/total, 8) == item["tail_ge"], "random")


def check_random(d, y, ids, report, selected):
    checked = 0
    base = d["S"] == y[:, None]
    for arm, schemes in report.items():
        hit = (d["D"] if arm == "R" else -d["S"]) == y[:, None]
        delta = hit.astype(int)-base
        pick = np.array([i in selected[arm] and i in ids for i in range(len(y))])
        for kind, stats in schemes.items():
            strata = defaultdict(list)
            for i in ids:
                if d["single" if kind == "single" else "eligible"][i]:
                    extra = d[{"tier": "tier", "noun": "name"}[kind]][i] if kind in ("noun", "tier") else ""
                    strata[d["panel"][i], extra].append(i)
            groups = list(strata.values())
            movable = sum(pick[g].sum() for g in groups if not pick[g].all())
            require(movable == stats["allocatable"], "fixed slots")
            changes = dict(errors=(~base[:, 0]).astype(int), q4=delta[:, 0], q8=delta[:, 1],
                           fewer_joint=hit.max(1).astype(int)-base.max(1),
                           both_correct=hit.min(1).astype(int)-base.min(1))
            for k, diff in changes.items():
                verify_distribution(stats[k], groups, diff, pick)
                checked += 1
    return checked


def main(root, previous, run, pin, out):
    results = load(run/"results.json", pin)
    d, rows = frozen(run, results["blind"])
    seal(previous/"blind", VOTES)
    old = array(previous/"blind/votes.npz")
    seal(root/"replay", DINO)
    seal(root/"locked", LOCKED)
    prior = load(root/"replay/decisions.json")
    refs = load(root/"locked/evidence.json")
    y = np.array([r["y"] for r in load(root/"corrected/labels.json", LABELS)])
    kinds = [independently_choose(r, v) for r, v in zip(rows, prior, strict=True)]
    boxes = np.array([hit(r, v) for r, v in zip(rows, refs, strict=True)])
    selected, tier = choices(rows, kinds)
    same(d["kind"], kinds)
    same(d["tier"], tier)
    same(d["eligible"], np.array(tier) >= 0)
    for field in ("single", "name", "state", "panel", "D", "D_tokens", "sha"):
        same(d[field], old[field])
    for arm, used in selected.items():
        for i in range(len(y)):
            new = i in used
            direct = new and arm in "RLC"
            votes = old["D"][i] if direct else old["S"][i]*(-1 if new else 1)
            same(d[arm][i], votes)
            same(d[arm+"_tokens"][i], old["D_tokens" if direct else "S_tokens"][i])
    bills = load(run/"blind/budget.json")
    checked = 0
    for p, report in results["panels"].items():
        ids = [i for i, r in enumerate(rows) if p == "all" or r["panel"] == p]
        checked += check_random(d, y, ids, report["random"], selected)
        for arm, values in report["outcomes"].items():
            correct = d[arm][ids] == y[ids, None]
            same(correct.sum(0), values["correct"])
            same((d[arm][ids] == 0).sum(0), values["unanswered"])
            require(int((~correct).all(1).sum()) == values["failed_together"]
                    and int(correct.all(1).sum()) == values["correct_together"], "paired success")
            bill = bills[p][arm]
            tokens = d[arm+"_tokens"][ids]
            same(tokens.sum(0), bill["tokens"])
            same(2*np.count_nonzero(tokens, axis=0), [bill["inputs"]]*2)
            same((d[arm][ids] != old["S"][ids]).sum(0), bill["changes"])
            require(bill["detector"] == sum(kinds[i] not in ("outside", "same_x", "other")
                                            for i in ids if arm not in "SC"), "detector count")
        for pair, metrics in report["paired"].items():
            for j, m in enumerate(("q4", "q8")):
                diff = (d[pair[0]][ids, j] == y[ids]).astype(int) - (d[pair[2]][ids, j] == y[ids])
                s = metrics[m]
                same([s["gain"], s["harm"], s["net"]], [(diff == 1).sum(), (diff == -1).sum(), diff.sum()])
        for key, table in report["sides"].items():
            cond = dict(single=d["single"], eligible=d["eligible"], unavailable=d["single"] & ~d["eligible"],
                        agree=d["kind"] == "agree", conflict=d["conflict"], review=d["review"], low=d["low"],
                        wide=d["wide"], unreviewed=d["conflict"] & ~d["review"])[key]
            pool = np.array([i for i in ids if cond[i]], dtype=int)
            require(set(boxes[pool]) == set(table["target"]), "object strata")
            for label, values in dict(total=table["total"], **table["target"]).items():
                sub = pool if label == "total" else pool[boxes[pool] == label]
                err = d["state"][sub] != y[sub]
                same([len(sub), err.sum(), 2*err.sum()-len(sub)],
                     [values["n"], values["errors"], values["flip_net"]])
                for j, m in enumerate(("q4", "q8")):
                    hit_d = old["D"][sub, j] == y[sub]
                    v = values["direct"][m]
                    same([v["gain"], v["harm"]], [sum(err & hit_d), sum(~err & ~hit_d)])
    summary = dict(rows=len(y), policy_votes=2*len(y)*len(selected), random_distributions=checked,
                   paired_comparisons=sum(2*len(v["paired"]) for v in results["panels"].values()),
                   results=pin, code=digest(Path(__file__)), evidence_verified=False)
    dump(out, summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "root previous run pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
