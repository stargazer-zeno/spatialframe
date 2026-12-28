"""Align three MirrorQA archives and freeze routing without reading answers.

python -B scripts/mq121_inputs.py MQ16 MQ33 MQ39 MQ69 MQ91 MQ101 MQ105 MQ116 NEW
Keep the aligned row data private. Only coverage.json is aggregate.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import components, plan
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq101_audit import SIZES, PINS, reorder
from mq105_prepare import SOURCES, choices, versions
from mq116_inputs import PINS as PROBE

PLAN = Path(__file__).resolve().parents[1]/"reports/mq121_body/protocol.md"
LEGS = "31f6a650fe9e7aa10a5a87c0b54aa5e82c0b52f5ed785da52036c3280e2c0b14"
same = np.testing.assert_array_equal


def route(side, recover, dual):
    single = side != 0
    require(not (dual & (single | recover)).any() and np.isin(side, [-1, 0, 1]).all(), "route collision")
    # 0 direct, 1 original double, 2 single, 3 recovered double
    base = dual.astype(int)
    s = np.where(single, 2, base)
    q = np.where(recover, 3, base)
    return dict(L=base, S=s, Q=q, V=np.where(single, 2, q), P=np.where(recover, 3, s))


def geometry(folder, hand):
    seal(folder/"data", SOURCES["hands" if hand else "lower"])
    data = [read(folder/"data"/(key+".jsonl")) for key in ("raw", "diagnostics", "anonymous")]
    return {v["sha"]: choices(hand, t, a) for v, t, a in zip(*data, strict=True)}


def coverage(d, take):
    s, q = d["side"] != 0, d["recover"]
    result = dict(n=int(take.sum()), groups=len(set(d["group"][take])),
                  original=int((take & (d["h"] != 0)).sum()), right=int((take & (d["side"] == 1)).sum()),
                  single=int((take & s).sum()), recovered=int((take & q).sum()),
                  overlap=int((take & q & s).sum()), single_only=int((take & s & ~q).sum()),
                  pair_only=int((take & q & ~s).sum()), neither=int((take & (d["V"] == 0)).sum()))
    require(sum(result[k] for k in ("original", "single_only", "pair_only", "overlap", "neither"))
            == result["n"], "partition")
    return result


def main(source, lower, hand, original, base, index, probe, legs, out):
    for folder, code in ((base/"inputs", SOURCES["index"]), (original/"data", PINS["body"]),
                         (index/"blind", SOURCES["body"]), (legs/"blind", LEGS)):
        seal(folder, code)
    require(seal(probe/"inputs", PROBE["inputs"])["version"] == versions(), "source version")
    a = array(index/"blind/body.npz")
    d = {k: a[k] for k in ("ids", "part", "h", "group")}
    ids = d["ids"]
    public, lookup, _, parts = plan(source)
    require(len(ids) == len(set(ids)) == 609 and min(ids) >= 0 and max(ids) < len(public), "whitelist")
    same(parts[ids], d["part"])
    same(components(public, lookup)[ids], d["group"])
    same(sorted(ids[d["part"] != "hand"]), np.flatnonzero(np.isin(parts, ["foot", "leg"])))
    old = reorder(load(base/"inputs/rows.json"), ids)
    rows = load(probe/"inputs/rows.json")
    same([r["i"] for r in rows], ids)
    require(len(set(d["group"])) == len({(r["group"], g) for r, g in zip(old, d["group"])})
            == len({r["group"] for r in old}) == 484, "groups")
    masks = {k: d["part"] == k for k in SIZES}
    hands = masks["hand"]
    z = array(legs/"blind/decisions.npz")
    for key in ("ids", "part", "group"):
        same(z[key], d[key][~hands])
    same(z["gap"], d["h"][~hands] == 0)
    side = np.zeros(len(ids), dtype=int)
    for k in MODELS:
        upper = array(index/"blind"/f"mirror_{k}.npz")
        same(upper["h"], d["h"][hands])
        same(upper["group"], d["group"][hands])
        state = upper["state"]
        side[hands] = np.where(abs(state) == 1, state, 0)
        same(side, array(original/"data"/f"{k}_mirror.npz")["single"])
    side[~hands] = z["side"]
    shapes = {True: geometry(hand, True), False: geometry(lower, False)}
    for r, ref, i, h, part in zip(rows, old, ids, d["h"], d["part"], strict=True):
        p = public[i]
        require(r["h"] == h and r["part"] == part and r["photo"]["sha"] == p["sha"]
                and p["name"] == r["photo"]["name"] and all(p[k] == r[k] for k in ("question", "options"))
                and all(r[k] == ref[k] for k in ("i", "part", "photo", "question", "options", "h", "xy")),
                "image, question or point mismatch")
        reason, xy, left = shapes[part == "hand"][p["sha"]]
        alt = 1-2*left if xy else 0
        require((r["reason"], r["alt_xy"], r["alt_h"]) == (reason, xy, alt)
                and bool(alt and not h) == r["recovered"], "alternative geometry")
    d.update(sha=np.array([r["photo"]["sha"] for r in rows]), side=side,
             alt=np.array([r["alt_h"] for r in rows]), recover=np.array([r["recovered"] for r in rows]))
    require(len(set(d["sha"])) == len(rows), "duplicate photo")
    same(d["recover"][~hands], z["question"])
    same(d["alt"][~hands][z["question"]], z["order"][z["question"]])
    d.update(route(side, d["recover"], d["h"] != 0))
    masks["all"] = np.ones(len(ids), bool)
    info = {k: coverage(d, mask) for k, mask in masks.items()}
    for name, counts in zip(masks, ((240, 184, 41, 6, 6), (245, 168, 24, 24, 6),
                                  (124, 83, 20, 12, 7), (609, 435, 85, 42, 19)), strict=True):
        same([info[name][k] for k in ("n", "original", "single", "recovered", "overlap")], counts)
    out.mkdir()
    np.savez(out/"routes.npz", **d)
    dump(out/"coverage.json", info)
    dump(out/"seal.json", dict(protocol=digest(PLAN), code=digest(Path(__file__)), legs=LEGS,
                               probe=PROBE["inputs"], body=SOURCES["body"], index=SOURCES["index"],
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(info, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "source lower hand original base index probe legs out".split():
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
