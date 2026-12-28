"""Recheck MQ137 in body order using raw poses, old bills and original strings.

python -B scripts/mq137_audit.py MQ16 MQ33 MQ132 MQ134 MQ136 RUN PIN RESULTS SHA NEW
Recompute predictions and counts independently of the screen-order decision path.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import dump, read
from mq30_data import plan
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require
from mq79_prepare import parse
from mq101_audit import answers
from mq105_prepare import SOURCES
from mq132_audit import reconstruct
from mq135_audit import high, area_winner
from mq136_audit import body_pair
from mq137_score import sealed, CONTRASTS
from mq136_lock import KEYS

same = np.testing.assert_array_equal


def compare(panel, hit, groups=None, prompt=None):
    require(panel["n"] == len(hit["E"]), "denominator")
    if not panel["n"]:
        return
    for k, v in hit.items():
        same(panel["scores"][k]["correct"], v.sum(0))
        same(panel["scores"][k]["both_wrong"], (~v.any(1)).sum())
    if "comparisons" not in panel:
        return
    require(set(panel["comparisons"]) == set(CONTRASTS), "comparisons")
    for key, row in panel["comparisons"].items():
        a, b = (hit[k] for k in key.split("-"))
        diff = a.astype(int)-b
        same(row["gain"], (a & ~b).sum(0))
        same(row["harm"], (b & ~a).sum(0))
        same(row["net"], a.sum(0)-b.sum(0))
        same(row["recovered"], (a.any(1) & ~b.any(1)).sum())
        same(row["introduced"], (b.any(1) & ~a.any(1)).sum())
        if groups is not None and len(set(groups)) > 1:
            totals = np.stack([diff.sum(0)-diff[groups == g].sum(0) for g in set(groups)])
            same(row["drop_group_range"], [totals.min(0), totals.max(0)])
        if prompt is not None:
            bal = np.mean([diff[prompt == p].mean(0) for p in set(prompt)], axis=0)
            np.testing.assert_allclose(row["prompt_pp"], 100*bal, atol=.000051, rtol=0)


def raw_vote(pts, size, part, polarity):
    centers, low, kind = body_pair(pts, size, part)
    if not centers:
        low = -high(pts, size, part)
        if low:
            kind = "height"
    return polarity*low, kind


def evidence(side, y, take):
    tally = Counter()
    for i in np.flatnonzero(take):
        observed = set(side[i]) - {0}
        key = "empty" if not observed else "both" if len(observed) == 2 else (
              "only_correct" if y[i] in observed else "only_wrong")
        tally[key] += 1
    return dict(n=int(take.sum()), **{k: tally[k] for k in ("only_correct", "only_wrong", "both", "empty")})


def main(source, lower, prior, base, last, root, pin, result, sha, out):
    report = load(result, sha)
    d, z, t, pred = sealed(prior, base, last, root, pin)
    seal(lower/"data", SOURCES["lower"])
    raw, diag = (read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics"))
    data = {r["sha"]: (r, info) for r, info in zip(raw, diag, strict=True)}
    public, lookup, _, _ = plan(source)
    old = array(last/"blind/votes.npz")["E"]
    cost = array(last/"blind/costs.npz")["E"]
    replay = {k: old.copy() for k in pred}
    bills = {k: cost.copy() for k in pred}
    direction = d["eligible"] & (d["code"] == "depth")
    rejected = direction & (d["index"] < 0)
    live, single, missing, conflict, nonempty = np.zeros((5, len(old)), bool)
    accepted = {k: np.zeros(len(old), bool) for k in "SAC"}
    sides = np.zeros_like(t["side"])
    kinds = np.full_like(t["kind"], "")
    for i in np.flatnonzero(rejected):
        item = public[d["ids"][i]]
        r, info = data[item["sha"]]
        n, parts = info["people"], d["part"][i]
        pol = parse(item["question"])[1]
        require(info["selection"]["question"]["index"] is None and n == z["people"][i], "prior refusal")
        if not pol or not 1 <= n <= 8:
            continue
        live[i], single[i] = True, n == 1
        j = area_winner(r["boxes"], n)
        require((j or -1) == t["area"][i] and len(r["joints"]) == n+1, "largest")
        size = r["boxes"][0][2:]
        for s, pts in enumerate(r["joints"][1:]):
            sides[i, s], kinds[i, s] = raw_vote(pts, size, parts, pol)
        scores = sides[i, :n]
        missing[i], conflict[i] = 0 in scores, -1 in scores and 1 in scores
        nonempty[i] = bool(np.any(scores))
        indices = dict(S=[0] if n == 1 else [], A=[j-1] if j else [], C=list(range(n)))
        for arm, idx in indices.items():
            same(idx, np.flatnonzero(t["ask_"+arm][i]))
            bills[arm][i, 7] += len(idx)
            total = sum(scores[idx])
            vote = int(np.sign(total)) if idx and abs(total) == len(idx) else 0
            require(vote == t[arm][i], "non-unanimous or incorrect body vote")
            if vote:
                accepted[arm][i] = True
                replay[arm][i] = vote
                bills[arm][i, :3] = 0
    same(sides, t["side"])
    same(kinds, t["kind"])
    same(live, t["live"])
    fees = array(root/"blind/costs.npz")
    for k in pred:
        same(replay[k], pred[k])
        same(bills[k], fees[k])
    all_rows = d["ids"] >= 0
    multi = live & ~single
    masks = dict(all=all_rows, direction=direction, rejected=rejected, barred=rejected & ~live,
                 live=live, single=single, multi=multi, partial=missing & nonempty, empty=live & ~nonempty,
                 conflict=conflict, missing_only=multi & missing & ~conflict, conflict_only=conflict & ~missing,
                 both=missing & conflict, unanimous=multi & accepted["C"],
                 largest_only=multi & accepted["A"] & ~accepted["C"],
                 **{"support_"+k: m for k, m in accepted.items()})
    counts = load(root/"selected/coverage.json")
    for name, m in masks.items():
        require(counts[name]["n"] == m.sum(), "scope")
        for arm in accepted:
            ref = counts[name]["policies"][arm]
            same([ref["calls"], ref["accepted"]], [bills[arm][m, 7].sum()-cost[m, 7].sum(),
                                                   (m & accepted[arm]).sum()])
    for key, rows in load(root/"blind/budget.json").items():
        for k in bills:
            same([rows[k][v] for v in KEYS], bills[k][masks[key]].sum(0))
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]), "train whitelist")
    hit = {k: v == y[:, None] for k, v in replay.items()}
    require(set(report["single"]) == set(masks), "panels")
    for key, m in masks.items():
        compare(report["single"][key], {k: v[m] for k, v in hit.items()}, d["group"][m], d["prompt"][m])
    strings = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    blocks = reconstruct(strings, [lookup[i]["group"] for i in d["ids"]], y, all_rows)
    a, b = np.array([p for t in blocks for p in t[1]]).T
    compare(report["fixed"], {k: v[a] & v[b] for k, v in hit.items()}, d["group"][a])
    for k, v in replay.items():
        same(report["fixed"]["scores"][k]["repeated"], (v[a] == v[b]).sum(0))
    for k, count in report["fixed"]["coverage"].items():
        same(count, (masks[k][a] | masks[k][b]).sum())
    both = ~hit["E"].any(1)
    for name in ("single", "multi", "live"):
        for label, take in (("all", masks[name]), ("both_wrong_E", masks[name] & both)):
            require(evidence(sides, y, take) == report["evidence"][name][label], "candidate set")
    def changes(k, m):
        gain = m[:, None] & hit[k] & ~hit["E"]
        harm = m[:, None] & ~hit[k] & hit["E"]
        return dict(gain_groups=[len(set(d["group"][v])) for v in gain.T],
                    harm_groups=[len(set(d["group"][v])) for v in harm.T],
                    changed_both=int((gain.all(1) | harm.all(1)).sum()),
                    corrected_pairs=((hit[k][a] & hit[k][b]) & ~(hit["E"][a] & hit["E"][b])
                                     & (m[a] | m[b])[:, None]).sum(0).tolist())
    checks = dict(checked_votes=len(y)*len(pred)*2, checked_costs=len(y)*len(pred),
                  remeasured=int((kinds != "").sum()), fixed_pairs=len(a),
                  all_single_equal=all(np.array_equal(replay["S"][single], replay[k][single]) for k in "AC"),
                  changes={k: {name: changes(k, masks[name]) for name in ("single", "multi", "live")}
                           for k in "SAC"})
    dump(out, checks)
    print(checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "lower", "prior", "base", "last", "root", "pin", "result", "sha", "out"):
        cli.add_argument(k, type=str if k in ("pin", "sha") else Path)
    main(**vars(cli.parse_args()))
