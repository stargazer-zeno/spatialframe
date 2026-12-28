"""Rebuild MQ72 observations and freeze two-scale decisions without answers.

python -B scripts/mq114_scale.py MQ33 MQ72 MQ91 MQ93 NEW
Only coverage.json is public. The sealed rows stay in the private archive.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq31_chains import extract, locate
from mq33_routing import MAX_PEOPLE
from mq39_track import link, unique
from mq61_score import array
import mq72_agent as agent
import mq72_observe as observer
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq93_fit import design, INPUT
from mq93_prepare import PREV
from mq105_prepare import matched, SOURCES

PLAN = Path(__file__).resolve().parents[1]/"reports/mq114_scale/protocol.md"


def evidence(pose, size, part, code):
    h, tools = observer.measurements(pose, size, part)
    xy, _ = locate([extract(pose, size, "coco133")], size, part, "middle", resolved=True)
    z = np.nan
    if code in agent.RULES:
        field, direction = agent.RULES[code]
        a, b = tools[:, observer.FIELDS.index(field)]
        z = (b-a)*direction/agent.CUT.get(field, .035)
    vote = agent.execute(code, tools, strict=True)
    require(vote == (np.sign(z) if abs(z) >= 1 else 0), "threshold")
    return h, xy, tools, z, vote


def follow(poses, people, size, part, code, old, h):
    """Resolve one track before looking at any crop action score."""
    if not h:
        return "no_pair", -1, np.nan
    links = [None] + [link(poses[0], b, size) for b in poses[1:]]
    j, why = unique(links, people)
    if j is None:
        return why, -1, np.nan
    side, new, _, z, _ = evidence(poses[j], size, part, code)
    if not side:
        return "lost_pair", j, np.nan
    if not matched(old, new, size):
        return "moved", j, np.nan
    if h != side:
        return "reordered", j, np.nan
    return "matched", j, z


def strata(d):
    labels = np.char.add(np.char.add(d["part"], "_"), d["code"])
    active = d["rule"] != 0
    for name in np.unique(labels[active]):
        yield name, np.flatnonzero(active & (labels == name))


def policies(d):
    active = d["rule"] != 0
    second = d["crop"]
    strong = active & (np.abs(second) >= 1)
    opposite = strong & (d["rule"]*second < 0)
    masks = dict(M=active, C=active & ~opposite, S=strong, A=strong & ~opposite)
    for arm in ("C", "A"):
        keep = np.zeros_like(active)
        for _, ix in strata(d):
            order = np.lexsort((d["ids"][ix], -np.abs(d["full"][ix])))
            keep[ix[order[:masks[arm][ix].sum()]]] = True
        masks["G"+arm] = keep
    return masks


def describe(d, masks, take):
    active = take & masks["M"]
    valid = active & np.isfinite(d["crop"])
    weak = valid & ~masks["S"]
    drift = np.abs(d["full"][valid]-d["crop"][valid])
    flips = active & ~masks["C"]
    stats = dict(n=int(take.sum()), groups=len(set(d["group"][take])),
                 pairs=int(sum((d["h"] != 0) & take)), original=int(active.sum()),
                 linked=int(sum(take & (d["track"] != -1))),
                 matched=int(sum(take & (d["status"] == "matched"))),
                 states=dict(Counter(d["status"][active].tolist())),
                 measured=int(valid.sum()), weak=int(weak.sum()),
                 weak_reverse=int(sum(weak & (d["rule"]*d["crop"] < 0))),
                 strong=int(sum(masks["S"] & take)), same=int(sum(masks["A"] & take)),
                 reverse=int(flips.sum()), reverse_groups=len(set(d["group"][flips])),
                 abs_z_change_p50_p90=np.round(np.percentile(drift, [50, 90]), 4).tolist()
                 if len(drift) else None)
    for key in MODELS:
        stats[key] = {}
        for arm in ("C", "S", "A", "GC", "GA"):
            diff = take & (d[key+arm] != d[key+"M"])
            stats[key][arm] = dict(changes=int(diff.sum()), groups=len(set(d["group"][diff])))
    return stats


def run(lower, old, base, prior, out):
    seal(lower/"data", SOURCES["lower"])
    seal(base/"inputs", SOURCES["index"])
    version = seal(old/"predictions", PREV)["version"]
    obs = seal(old/"observe", version["features"])
    require(version["agent"] == digest(Path(agent.__file__))
            and obs["code"] == digest(Path(observer.__file__)), "measurement version")
    bank = design(prior/"input")
    take = np.isin(bank["part"], ("foot", "leg"))
    d = {k: bank[k][take] for k in ("ids", "part", "group", "rule", "h")}
    require(len(set(d["ids"])) == len(d["ids"]) == 369 and len(set(d["group"])) == 285, "panel")
    tools = array(old/"observe/bank.npz")["tools"][take]
    by = {r["photo"]["sha"]: r for r in load(base/"inputs/rows.json") if r["part"] != "hand"}
    raw, diagnostics = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics")]
    rows = []
    for t, (i, q, rec, diag) in enumerate(zip(d["ids"], bank["text"][take], raw,
                                              diagnostics, strict=True)):
        item = by.pop(rec["sha"])
        size, part = item["photo"]["size"], item["part"]
        poses, count = rec["joints"], diag["people"]
        require(i == item["i"] and item["question"] == q and part == d["part"][t]
                and item["group"] == d["group"][t] and rec["i"] == t, "photo binding")
        require(not diag["subject_verified"] and diag["selection"]["frame"]["index"] == 0
                and rec["boxes"][0] == [0, 0, *size] and len(poses) == len(rec["boxes"])
                and len(poses) == 1+min(count, MAX_PEOPLE), "frame")
        code = agent.parse(q)
        h, xy, features, z, rule = evidence(poses[0], size, part, code)
        np.testing.assert_array_equal(features, tools[t])
        np.testing.assert_array_equal(xy, item["xy"])
        require(h == item["h"] == d["h"][t] and rule == d["rule"][t], "full vote")
        status, track, other = follow(poses, count, size, part, code, xy, h)
        rows.append((code, z, status, track, other, len(poses)-1))
    require(not by, "unused photos")
    for name, col in zip(("code", "full", "status", "track", "crop", "boxes"), zip(*rows), strict=True):
        d[name] = np.array(col)
    masks = policies(d)
    d.update({"use_"+k: v for k, v in masks.items()})
    budget = {}
    for key in MODELS:
        ref = array(old/"predictions"/(key+".npz"))
        calls = ref["R_calls"][take]
        np.testing.assert_array_equal(calls, ref["M_calls"][take])
        np.testing.assert_array_equal(calls[:, 1], bank[key+"_more"][take])
        np.testing.assert_array_equal(calls[:, 0], d["h"] != 0)
        np.testing.assert_array_equal(calls[:, 2], d["h"] == 0)
        d[key+"R"] = ref["R"][take]
        np.testing.assert_array_equal(d[key+"R"], bank[key+"_R"][take])
        for arm, use in masks.items():
            d[key+arm] = agent.answer(d["rule"]*use, d["h"], d[key+"R"])
        np.testing.assert_array_equal(d[key+"M"], ref["M"][take])
        np.testing.assert_array_equal(d[key+"M"], bank[key+"_M"][take])
        budget[key] = dict(calls=calls.sum(0).tolist(), inputs=int(calls.sum()+calls[:, 2].sum()),
                           vs_F=int(sum(d[key+"R"] != ref["F"][take])))
    cohort = dict(all=np.ones(len(rows), bool), foot=d["part"] == "foot", leg=d["part"] == "leg")
    scopes = {k: describe(d, masks, v) for k, v in cohort.items()}
    actions = {name: describe(d, masks, np.isin(np.arange(len(rows)), ix)) for name, ix in strata(d)}
    possible = any(scopes["all"][k][a]["changes"] for k in MODELS for a in ("C", "A"))
    coverage = dict(scopes=scopes, actions=actions, possible=possible, budget=budget,
                    boxes=int(d["boxes"].sum()), active_boxes=int(sum(d["boxes"][masks["M"]])))
    out.mkdir()
    np.savez(out/"decisions.npz", **d)
    dump(out/"coverage.json", coverage)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PLAN),
         inputs=[SOURCES["lower"], SOURCES["index"], PREV, INPUT],
         files={p.name: digest(p) for p in out.iterdir()}))
    for k, group in scopes.items():
        print(k, group["states"], group["strong"], group["reverse"], group["q4"], group["q8"])
    print("can change", possible, budget, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "lower old base prior out".split():
        cli.add_argument(name, type=Path)
    run(*vars(cli.parse_args()).values())
