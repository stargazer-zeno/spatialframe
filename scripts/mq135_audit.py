"""Independently check MQ135 measurement, cost and score records.

python -B scripts/mq135_audit.py MQ16 MQ33 MQ132 MQ134 RUN PIN RESULT SHA NEW_JSON
Use saved proposals, scalar arithmetic and a second string-based pairing pass.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import dump, read
from mq30_data import plan
from mq61_score import array
from mq72_agent import parse, RULES
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers
from mq105_prepare import SOURCES
from mq124_audit import scalar
from mq132_audit import reconstruct
from mq135_score import sealed, CONTRASTS

same = np.testing.assert_array_equal


def high(pts, size, part):
    def y(j):
        x, v, c = pts[j]
        return v if c >= .5 and 0 <= x < size[0] and 0 <= v < size[1] else None
    def side(j):
        if part == "leg":
            return y(15+j)
        heel = y(19+3*j)
        toes = [y(k+3*j) for k in (17, 18) if y(k+3*j) is not None]
        if heel is not None and toes:
            return (heel+sum(toes)/len(toes))/2
    a, b = side(0), side(1)
    if a is None or b is None or abs(a-b)/size[1] <= 1e-12:
        return 0
    return 1 if b < a else -1


def area_winner(boxes, count):
    if not 1 <= count <= 8:
        return None
    areas = [(r-l)*(b-t) for l, t, r, b in boxes[1:]]
    require(len(areas) == count, "person count")
    largest = max(areas)
    return 1+areas.index(largest) if areas.count(largest) == 1 else None


def compare(panel, hits, prompt=None):
    require(panel["n"] == len(hits["M"]), "denominator")
    if not panel["n"]:
        return
    for k, value in hits.items():
        rec = panel["scores"][k]
        same(rec["correct"], value.sum(0))
        same(rec["joint_failure"], sum(~value.any(1)))
        items = value if prompt is None else np.stack([value[prompt == q].mean(0) for q in set(prompt)])
        np.testing.assert_allclose(100*items.mean(0), rec["pct"], atol=.000051, rtol=0)
    for contrast in CONTRASTS:
        a, b = (hits[k] for k in contrast.split("-"))
        ref = panel["comparisons"][contrast]
        same(ref["gain"], (a & ~b).sum(0))
        same(ref["harm"], (b & ~a).sum(0))
        same(ref["net"], a.sum(0)-b.sum(0))


def audit_pose(raw, diag, q, part, code):
    size = raw["boxes"][0][2:]
    selected = diag["selection"]
    j = selected["question"]["index"]
    k = area_winner(raw["boxes"], diag["people"])
    require(k == selected["largest"]["index"] and code == parse(q), "request mismatch")
    obs = {}
    for prefix, index in (("Q", j), ("A", k)):
        g = f = 0
        if j and index:
            pose = raw["joints"][index]
            g = scalar(pose, size, part, code)[0]
            f = high(pose, size, part)
        obs.update({prefix+"G": g, prefix+"H": f if g else 0, prefix+"F": f})
    return j, k, obs


def main(source, lower, prior, previous, root, pin, result, sha, out):
    report = load(result, sha)
    d, z, pred = sealed(prior, previous, root, pin)
    seal(lower/"data", SOURCES["lower"])
    items = [read(lower/"data"/(name+".jsonl")) for name in ("raw", "diagnostics")]
    data = {a["sha"]: (a, b) for a, b in zip(*items, strict=True)}
    public, lookup, _, _ = plan(source)
    charges = array(root/"blind/costs.npz")
    old = array(previous/"blind/charges.npz")["M"]
    requests = array(root/"blind/poses.npz")
    expected = {k: old.copy() for k in pred}
    replay = {k: pred["M"].copy() for k in pred}
    for i in np.flatnonzero(d["eligible"]):
        item = public[d["ids"][i]]
        raw, info = data[item["sha"]]
        code = d["code"][i]
        j, k, obs = audit_pose(raw, info, item["question"], d["part"][i], code)
        require((j or -1) == d["index"][i] and (k or -1) == z["area"][i], "box disagreement")
        single = d["route"][i] == "single"
        for arm, vote in obs.items():
            require(vote == z[arm][i], "wrong observation")
            new = j if arm.startswith("Q") else k
            measure = arm.endswith("F") or code in RULES
            ask = {new} if j and new and measure else set()
            if not single and not vote and j:
                ask.add(j)
            same(sorted(ask), [s for s in requests[arm][i] if s > 0])
            bill = expected[arm][i]
            bill[5:] = [1, len(raw["det"]), len(ask)] if measure or not single else [0, 0, 0]
            if vote:
                bill[:3] = 0
                replay[arm][i] = vote
    for k in pred:
        same(replay[k], pred[k])
        same(charges[k], expected[k])
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]), "source identity")
    hit = {k: v == y[:, None] for k, v in replay.items()}
    repairs = hit["QG"] & ~hit["M"]
    same(repairs[:, 0], repairs[:, 1])
    q, a = z["QG"] != 0, z["AG"] != 0
    all_rows = d["ids"] >= 0
    scan = d["eligible"] & ((d["route"] != "single") | d["allowed"])
    switch = (d["index"] > 0) & (z["area"] > 0) & (d["index"] != z["area"])
    added = ~q & (z["QF"] != 0)
    masks = dict(all=all_rows, eligible=d["eligible"], repairs=repairs[:, 0], scan=scan,
                 selected=scan & (d["index"] > 0), many_selected=scan & (d["index"] > 0) & (z["people"] > 1),
                 different=scan & switch, different_all=switch, different_rule=switch & d["allowed"],
                 both=q & a, q_support=q, a_support=a, a_only=a & ~q, q_only=q & ~a,
                 q_higher=added, a_higher=~a & (z["AF"] != 0), added_depth=added & (d["code"] == "depth"),
                 q_disagree=z["QH"]*z["QG"] < 0, a_disagree=z["AH"]*z["AG"] < 0)
    masks["same_person_rule_disagree"] = q & a & ~switch & masks["q_disagree"]
    for key in ("foot", "hand", "leg"):
        masks[key] = d["part"] == key
    for key in ("direct", "single", "restored"):
        masks[key] = (d["route"] == key) & masks["eligible"]
    for key in set(d["code"][d["eligible"]]):
        masks["rule_"+key] = d["eligible"] & (d["code"] == key)
    require(set(masks) == set(report["single"]), "missing single-image table")
    for name, m in masks.items():
        compare(report["single"][name], {k: v[m] for k, v in hit.items()})
    qtext = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    blocks = reconstruct(qtext, [lookup[i]["group"] for i in d["ids"]], y, all_rows)
    for panel, pos in (("fixed", 1), ("exhaustive", 2)):
        l, r = np.array([p for b in blocks for p in b[pos]]).T
        for name, t in report[panel].items():
            sel = masks[name][l] | masks[name][r]
            compare(t, {k: x[l[sel]] & x[r[sel]] for k, x in hit.items()},
                    d["prompt"][l[sel]] if pos == 2 else None)
            if t["n"]:
                for arm, x in hit.items():
                    same(t["scores"][arm]["repeated"], (x[l[sel]] ^ x[r[sel]]).sum(0))
                    same(t["scores"][arm]["reversed"], (~(x[l[sel]] | x[r[sel]])).sum(0))
    keep = masks["repairs"]
    details = dict(repaired_by={k: x[keep].sum(0).tolist() for k, x in hit.items()},
        repair_people=dict(Counter(map(str, z["people"][keep]))),
        repair_rules=dict(Counter(d["code"][keep])),
        disagreement_rules=dict(Counter(d["code"][masks["q_disagree"]])),
        added_rules=dict(Counter(d["code"][added])),
        identical_QG_AG=bool(np.array_equal(pred["QG"], pred["AG"])),
        identical_QH_AH=bool(np.array_equal(pred["QH"], pred["AH"])),
        checked_votes=len(y)*len(pred)*2, checked_costs=len(y)*len(pred), raw_records=len(data))
    dump(out, details)
    print(details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "lower", "prior", "previous", "root", "pin", "result", "sha", "out"):
        parser.add_argument(k, type=str if k in ("pin", "sha") else Path)
    main(**vars(parser.parse_args()))
