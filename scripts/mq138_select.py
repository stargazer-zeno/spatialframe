"""Verify the training roster and run the integrated controller from raw observations.

python -B scripts/mq138_select.py MQ16 MQ8 MQ33 MQ79 CAPTURE MQ122 MQ124 MQ134 MQ136 MQ137 NEW
Read no model outputs or answers. Only aggregate observation coverage is public.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan, components
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq122_inputs import MAPS, PHOTOS
from mq123_inputs import SELECTED
from mq124_replay import schedule
from mq129_select import MEASURES
from mq132_select import keys
from mq137_select import history
import mq138_policy as policy

PLAN = Path(__file__).resolve().parents[1]/"reports/mq138_integrated/protocol.md"
PEOPLE = "593cdea3ae225bda29e928636062aebc2cbb713f9af02c0e038e15c0aef6c3d3"
same = np.testing.assert_array_equal


def subset(d):
    return dict(all=d["ids"] >= 0, **{k: d["part"] == k for k in ("hand", "foot", "leg")})


def prior_rows(source, base, measures, local, direction, people):
    d, z = history(local, direction)
    seal(people/"selected", PEOPLE)
    t = array(people/"selected/observations.npz")
    same(t["ids"], d["ids"])
    seal(measures/"selected", MEASURES)
    obs = array(measures/"selected/measures.npz")
    seal(base/"selected", SELECTED)
    rows = load(base/"selected/rows.json")
    same([r["i"] for r in rows], obs["ids"])
    ix = np.argsort(obs["ids"])
    for k in ("ids", "sha", "group", "part"):
        same(obs[k][ix], d[k])
    original = [schedule(rows[j], obs["M"][j]) for j in ix]
    same([r["kind"] for r in original], d["route"])
    public, idx, _, parts = plan(source)
    ids = d["ids"]
    require(len(set(ids)) == len(set(d["sha"])) == len(ids) == 609, "source")
    same(d["sha"], [public[i]["sha"] for i in ids])
    same(d["part"], parts[ids])
    same(d["prompt"], keys([public[i] for i in ids]))
    same(d["group"], components(public, idx)[ids])
    same(d["source"], [idx[i]["group"] for i in ids])
    project = np.where(z["mapping"] != 0, z["low"], z["height"])*z["pol"]
    expected = dict(local=d["vote"], projection=project, supplement=t["S"])
    hits = np.column_stack([v != 0 for v in expected.values()])
    require((hits.sum(1) <= 1).all() and not hits[~d["eligible"]].any(), "overlap")
    same(hits.sum(0), [11, 23, 4])
    return d, original, public, idx, expected, t


def reader(hand, lower, depth, cap):
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    names = {r["id"]: r["sha"] for r in checked(hand, "public.jsonl", "inputs.seal.json")}
    poses = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    seal(depth/"data", PHOTOS)
    frames = load(depth/"data/images.json")
    loc = {r["sha"]: j for j, r in enumerate(frames)}
    meta = load(cap/"seal.json", MAPS)
    require(len(legs) == 369 and len(loc) == 91 and
            load(cap/"config.json", meta["files"]["config.json"])["images"] == digest(depth/"data/images.json"),
            "inventory")

    def bind(part, sha, key):
        if part == "hand":
            require(names[key] == sha, "hand source")
            pts, size = poses[key]["joints"], poses[key]["size"]
        else:
            raw = legs[sha]
            pts, size = raw["joints"][0], raw["boxes"][0][2:]
        cached = []

        def maps():
            if not cached:
                j = loc[sha]
                name = f"maps/{j}.npy"
                require(frames[j]["size"] == size and digest(cap/name) == meta["files"][name], "depth")
                cached.append(np.load(cap/name, allow_pickle=False))
                require(cached[0].shape == (2, *size[::-1]), "map size")
            return cached[0]

        def run(q, arm):
            actual = dict(frame=int(arm != "D"), depth=0, detector=0, boxes=[])

            def depth_request():
                actual["depth"] += 2
                return maps()

            def detect(req):
                require(part != "hand", "unexpected hand detector")
                actual["detector"] += len(raw["det"])
                return raw["det"]

            def crop(k, box):
                require(part != "hand" and list(box) == raw["boxes"][k], "crop")
                actual["boxes"].append(k)
                return raw["joints"][k]

            result = policy.dispatch(q, part, size, pts, depth_request, detect, crop, arm)
            require(result["use"] == actual and len(set(actual["boxes"])) == len(actual["boxes"]),
                    "unbilled or duplicate request")
            return result
        return run
    return bind


def coverage(routes, mask):
    result = {}
    for arm, rows in routes.items():
        subset_rows = [rows[i] for i in np.flatnonzero(mask)]
        counts = Counter(r["kind"] for r in subset_rows)
        uses = [r["use"] for r in subset_rows]
        result[arm] = dict(n=len(uses), routes=dict(counts), inputs=2*sum(counts[k] for k in policy.PAID),
                           frame_poses=sum(u["frame"] for u in uses), depth_views=sum(u["depth"] for u in uses),
                           detection_images=sum(u["detector"] > 0 for u in uses),
                           detection_categories=sum(u["detector"] for u in uses),
                           crop_poses=sum(len(u["boxes"]) for u in uses))
    return result


def references(d, rows, original, expected, t):
    for i, (r, old) in enumerate(zip(rows["M"], original, strict=True)):
        require(old["sha"] == d["sha"][i] and old["i"] == d["ids"][i], "M source")
        for k in ("kind", "vote", "order", "xy"):
            require(r[k] == old[k], "baseline "+k)
        use = r["use"]
        require(old["use"] == dict(detector=use["detector"], depth=use["depth"], crop=len(use["boxes"])),
                "baseline calls")
    for arm, a in (("Full", "S"), ("Max", "A"), ("Consensus", "C")):
        for kind, vector in dict(expected, supplement=t[a]).items():
            same([r["vote"] if r["kind"] == kind else 0 for r in rows[arm]], vector)
        for i, r in enumerate(rows[arm]):
            if r["kind"] not in policy.NEW:
                require(all(r[k] == rows["M"][i][k] for k in ("kind", "order", "vote", "xy")), "fallback")
    require(rows["Anonymous"] == rows["Full"], "anonymous selection")


def main(source, hand, lower, depth, cap, base, measures, local, direction, people, out):
    d, original, public, idx, expected, t = prior_rows(source, base, measures, local, direction, people)
    bind = reader(hand, lower, depth, cap)
    routes = {k: [] for k in policy.ARMS}
    for i, sha, part in zip(d["ids"], d["sha"], d["part"], strict=True):
        run = bind(part, sha, idx[i]["id"])
        for arm in routes:
            routes[arm].append(run(public[i]["question"], arm))
    references(d, routes, original, expected, t)
    report = {k: coverage(routes, m) for k, m in subset(d).items()}
    report["overrides"] = {k: dict(Counter(d["route"][v != 0])) for k, v in expected.items()}
    out.mkdir()
    np.savez(out/"roster.npz", **{k: d[k] for k in ("ids", "sha", "part", "group", "source", "prompt")})
    dump(out/"routes.json", routes)
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(plan=digest(PLAN), code=digest(Path(__file__)), people=PEOPLE,
         policy=digest(Path(policy.__file__)), files={k: digest(out/k) for k in
         ("roster.npz", "routes.json", "coverage.json")}))
    for k in ("M", "Full", "Max", "Consensus"):
        print(k, report["all"][k])
    print(report["overrides"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=11, type=Path)
    main(*cli.parse_args().paths)
