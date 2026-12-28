"""Recheck MQ136 in body order using raw poses, old bills and original strings.

python -B scripts/mq136_audit.py MQ16 MQ33 MQ132 MQ134 RUN PIN RESULTS SHA NEW
Recompute predictions and counts independently of the screen-order decision path.
"""
import argparse
import math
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
from mq135_audit import high
from mq136_score import sealed, CONTRASTS
from mq136_lock import KEYS

same = np.testing.assert_array_equal


def body_pair(pts, size, part):
    """Build anatomical midpoints without mq31 selection or sorting by screen."""
    def valid(j):
        x, y, p = pts[j]
        return (x, y) if 0 <= x < size[0] and 0 <= y < size[1] and p >= .5 else None
    positions = []
    for j in (0, 1):
        if part == "leg":
            start, end = valid(13+j), valid(15+j)
        else:
            start = valid(19+3*j)
            tips = [valid(i+3*j) for i in (17, 18) if valid(i+3*j)]
            end = tuple(sum(x)/len(tips) for x in zip(*tips)) if tips else None
        if not start or not end:
            return [], 0, "missing"
        positions.append(tuple((x+y)/2 for x, y in zip(start, end)))
    a, b = positions
    if a[0] == b[0] or math.dist(a, b) < max(8, min(size)*.035):
        return [], 0, "spacing"
    if abs(b[1]-a[1]) <= 1e-12:
        return positions, 0, "tie"
    return positions, 1 if b[1] > a[1] else -1, "pair"


def compare(panel, hit, groups=None, prompt=None):
    require(panel["n"] == len(hit["M"]), "denominator")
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


def main(source, lower, prior, previous, root, pin, result, sha, out):
    report = load(result, sha)
    d, z, pred = sealed(prior, previous, root, pin)
    seal(lower/"data", SOURCES["lower"])
    raw, diag = (read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics"))
    data = {r["sha"]: (r, t["selection"]["question"]["index"]) for r, t in zip(raw, diag, strict=True)}
    public, lookup, _, _ = plan(source)
    cost = array(previous/"blind/charges.npz")
    old = array(previous/"blind/votes.npz")
    replay = {k: old["M"].copy() for k in pred}
    bills = {k: cost["M"].copy() for k in pred}
    direction = d["eligible"] & (d["code"] == "depth")
    main_rows, extra = np.zeros((2, len(direction)), bool)
    images, points = [], []
    for i in np.flatnonzero(direction):
        r = public[d["ids"][i]]
        frame, j = data[r["sha"]]
        size = frame["boxes"][0][2:]
        axis, pol, cat = parse(r["question"])
        require((axis, pol, cat) == (z["axis"][i], z["pol"][i], z["category"][i]), "request")
        status, centers, lower_mid, lower_y = "no_box", [], 0, 0
        if j:
            pts, part = frame["joints"][j], d["part"][i]
            centers, lower_mid, status = body_pair(pts, size, part)
            lower_y = -high(pts, size, part)
        require(z["status"][i] == status and z["low"][i] == lower_mid and z["height"][i] == lower_y,
                "anatomical vote")
        if not pol:
            continue
        main_rows[i] = bool(lower_mid)
        extra[i] = bool(not centers and lower_y)
        if lower_mid:
            images.append(dict(name=r["name"], sha=r["sha"], size=size))
            mapping = 1 if centers[0][0] < centers[1][0] else -1
            points.append(dict(i=int(i), centers=[list(x) for x in sorted(centers)], mapping=mapping, pol=pol))
        for k in set(pred)-{"M"}:
            bill = bills[k][i]
            bill[5:] = [1, len(frame["det"]), int(bool(j))]
            if not (main_rows[i] or (extra[i] and k.startswith("E"))):
                continue
            if k.endswith("Q"):
                replay[k][i] = old["Q"][i]
                same(bill[3:], cost["Q"][i, 3:])
                bill[:3] = cost["Q"][i, :3]
            else:
                factor = {"P": pol, "E": pol, "R": -pol, "L": 1, "U": -1}[k[-1]]
                replay[k][i] = factor*(lower_mid or lower_y)
                bill[:3] = 0
    require(images == load(root/"selected/images.json") and points == load(root/"selected/points.json"),
            "request or coordinates")
    fees = array(root/"blind/costs.npz")
    for k in pred:
        same(replay[k], pred[k])
        same(bills[k], fees[k])
    all_rows = d["ids"] >= 0
    height = z["height"] != 0
    extended = main_rows | extra
    known = direction & (z["axis"] != 0)
    masks = dict(all=all_rows, direction=direction, known=known, person=direction & (d["index"] > 0),
                 located=known & (d["index"] > 0), bilateral=direction & (d["alt"] != 0),
                 height=height, unresolved=height & ~known, main=main_rows, extra=extra,
                 extended=extended, rest=direction & ~extended)
    for key, rows in load(root/"blind/budget.json").items():
        for k in bills:
            same([rows[k][v] for v in KEYS], bills[k][masks[key]].sum(0))
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]), "train whitelist")
    hit = {k: v == y[:, None] for k, v in replay.items()}
    require(set(report["single"]) == set(masks), "panels")
    for key, m in masks.items():
        compare(report["single"][key], {k: v[m] for k, v in hit.items()}, d["group"][m], d["prompt"][m])
    strata = dict(rare=~z["frequent"], common=z["frequent"], one=z["people"] == 1, multiple=z["people"] > 1)
    for key, row in report["within_main"].items():
        m = main_rows & strata.get(key, (d["part"] == key) | (d["route"] == key) | (z["category"] == key))
        compare(row, {k: v[m] for k, v in hit.items()})
    strings = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    blocks = reconstruct(strings, [lookup[i]["group"] for i in d["ids"]], y, all_rows)
    a, b = np.array([p for t in blocks for p in t[1]]).T
    compare(report["fixed"], {k: v[a] & v[b] for k, v in hit.items()}, d["group"][a])
    for k, v in replay.items():
        same(report["fixed"]["scores"][k]["repeated"], (v[a] == v[b]).sum(0))
    for k, count in report["fixed"]["coverage"].items():
        same(count, (masks[k][a] | masks[k][b]).sum())
    def subset(m):
        return dict(n=int(m.sum()), groups=len(set(d["group"][m])),
                    correct={k: hit[k][m].sum(0).tolist() for k in ("M", "P", "E", "EL")},
                    joint_failure=int((~hit["E"][m].any(1)).sum()))
    wrong = main_rows & ~hit["P"][:, 0]
    full = z["height"][height]
    checks = dict(checked_votes=len(y)*len(pred)*2, checked_costs=len(y)*len(pred), requests=len(images),
                  main_diff_low=int((pred["P"] != pred["L"]).any(1).sum()),
                  extended_diff_low=int((pred["E"] != pred["EL"]).any(1).sum()),
                  main_errors=subset(wrong), extended_rare=subset(extended & ~z["frequent"]),
                  extended_frequent=subset(extended & z["frequent"]), missing=subset(direction & ~extended),
                  no_box=subset(direction & (d["index"] < 0)), missing_joints=subset(z["status"] == "missing"),
                  with_pair_no_polarity=subset(masks["unresolved"]),
                  all_height=dict(low=int((full == y[height]).sum()), high=int((-full == y[height]).sum())),
                  main_height_disagreements=int((z["low"][main_rows] != z["height"][main_rows]).sum()))
    dump(out, checks)
    print(checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "lower", "prior", "previous", "root", "pin", "result", "sha", "out"):
        cli.add_argument(k, type=str if k in ("pin", "sha") else Path)
    main(**vars(cli.parse_args()))
