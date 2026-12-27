"""Recount MQ89 paired decisions and compute a hindsight ceiling on the 42 training queries.

python -B scripts/mq89_check.py MQ88 RUN MQ76 TREE TRAIN_JSON PROBE NEW_JSON
Reuses versioned training data. Uses a distance transform and separate counting path.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq8_visor import center
from mq8_contacts import box
from mq22_source import entries, check
from mq75_contact import rectangle
from mq75_data import require, SEED, raster
from mq76_score import check_inputs
from mq89_extract import archive, recover

MAIN = "bda97c77c562316b5ea0d7819bde859892b9b0a42edcb6f2ccb0e666e5b3bf0e"
PILOT = "eec6d3f87bbc25abcfd3de25de926c20cdd4df3da58d65afc3c5269242fbdce6"


def variants(binary):
    import cv2
    from scipy.ndimage import label, find_objects
    raw = binary.astype(bool)
    ids, _ = label(raw, structure=np.ones((3, 3)))
    rect, hull, whole = (np.zeros_like(raw, np.uint8) for _ in range(3))
    for i, section in enumerate(find_objects(ids), start=1):
        rect[section] = 1
        points = np.argwhere(ids[section] == i)[:, ::-1].astype(np.int32).copy()
        cv2.fillConvexPoly(hull[section], cv2.convexHull(points), 1)
    if raw.any():
        whole[find_objects(raw.astype(np.uint8))[0]] = 1
    return whole, rect, hull | raw.astype(np.uint8), raw.astype(np.uint8)


def verify_counts(item, hands, masks):
    import cv2
    require(item["den"] == [int(m.sum()) for m in hands], "hand areas")
    for k, m in enumerate(masks):
        dt = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)
        actual = [int(m.sum())]+[int((dt[h.astype(bool)] <= 3).sum()) for h in hands]
        require(item["values"][k] == actual, f"distance counts differ in column {k}")


def direct(rows, selected, obs, tree, raw, cache):
    by = {(rows[i]["video"], rows[i]["image"]): i for i in selected}
    tested = 0
    for path, meta in entries(tree, raw, cache).values():
        blob = path.read_bytes()
        check(blob, meta)
        for f in json.loads(blob)["video_annotations"]:
            i = by.pop((path.stem, f["image"]["name"]), None)
            if i is None:
                continue
            hands = sorted([a for a in f["annotations"] if a["name"] in ("left hand", "right hand")],
                           key=lambda a: center(box(a)))
            frames = [rectangle(h) for h in hands]
            objects = {a["id"]: a for a in f["annotations"]}
            for j, t in enumerate(rows[i]["targets"]):
                target = objects[hands[int(rows[i]["gold"][j] > 0)]["in_contact_object"]]
                require(t["name"] == target["name"].strip().casefold(), "association")
                base = rectangle(target)
                union = np.zeros_like(base)
                for poly in target["segments"]:
                    if len(poly) >= 3:
                        part = {"segments": [poly]}
                        if box(part):
                            union |= rectangle(part)
                        else:
                            p = np.rint(np.asarray(poly)/4).astype(int)
                            x, y = np.maximum(p.min(axis=0), 0)
                            u, v = p.max(axis=0)
                            if u >= x and v >= y:
                                union[y:v+1, x:u+1] = 1
                verify_counts(obs[i][j], frames, (base, union, *variants(raster(target))))
                tested += 1
    require(not by, "missing review frame")
    return tested


def choose(item, r, j, names):
    p = r["targets"][j]["point"]
    d = (math.dist(p, r["hands"][0])-math.dist(p, r["hands"][1]))/1920
    den = item["den"]
    result = {}
    for k, (_, a, b) in zip(names, item["values"], strict=True):
        gap = (b*den[0]-a*den[1])/(den[0]*den[1])
        m = d if abs(gap) <= 1e-10 else gap
        result[k] = int(m > 1e-10)-int(m < -1e-10)
    return result


def check_table(rows, choices, groups, report, boot=False):
    require(len(groups) == report["n"], "unit count")
    hits = {k: np.array([int(all(choices[i, j][k] == rows[i]["gold"][j] for i, j in g))
                         for g in groups]) for k in report["hits"]}
    require({k: int(x.sum()) for k, x in hits.items()} == report["hits"], "joint count")
    people = sorted({rows[i]["person"] for g in groups for i, _ in g})
    include = np.array([[all(rows[i]["person"] != p for i, _ in g) for g in groups]
                        for p in people], dtype=int)
    if boot:
        counts = 1-include
        draws = np.random.default_rng(SEED).choice(len(people), (10000, len(people)))
        mix = np.stack([(draws == i).sum(1) for i in range(len(people))], axis=1)
    for tag, entry in report["changes"].items():
        a, b = tag.split("-")
        diff = hits[a]-hits[b]
        omit = include @ diff
        require([int(omit.min()), int(omit.max())] == entry["omit"] and
                int(diff.sum()) == entry["net"] and int((diff == 1).sum()) == entry["gain"]
                and int((diff == -1).sum()) == entry["harm"], "contrast")
        if boot:
            rates = 100*(mix @ (counts @ diff))/(mix @ counts.sum(1))
            require(np.allclose(np.quantile(rates, [.025, .975]), entry["ci"], atol=1e-10, rtol=0),
                    "interval")


def ceiling(rows, predictions, ids, arms):
    correct = defaultdict(list)
    for i, j in ids:
        correct[i].append(any(predictions[i, j][k] == rows[i]["gold"][j] for k in arms))
    errors = [i for i, v in correct.items() if not all(v)]
    return dict(hits=sum(sum(v) for v in correct.values()),
                both=sum(all(v) for v in correct.values() if len(v) == 2),
                shared_errors=sum(len(v)-sum(v) for v in correct.values()),
                affected_frames=len(errors), affected_people=len({rows[i]["person"] for i in errors}))


def run(previous, root, pilot, tree, raw, cache, out):
    import cv2
    cv2.setNumThreads(1)
    require(digest(root/"summary.json") == MAIN and digest(root/"replay/replay.json") == PILOT,
            "previous reports changed")
    rows, stages, pairs = archive(previous)
    obs = recover(root/"data")
    summary = json.loads((root/"summary.json").read_bytes())
    replay = json.loads((root/"replay/replay.json").read_bytes())
    choices = {(i, j): choose(item, rows[i], j, "BPRCVH")
               for i, v in obs.items() for j, item in enumerate(v)}
    first, videos = {}, {}
    for i in sorted(stages["clean"], key=lambda n: rows[n]["file"]):
        r = rows[i]
        first.setdefault((r["video"], r["clip"]), i)
        videos.setdefault(r["video"], i)
    strict = [i for p in pairs for i in p]
    sampled = set(videos.values()) | set(stages["local"]) | set(strict)
    reviewed = direct(rows, sampled, obs, tree, raw, cache)
    print("training geometry", len(sampled), reviewed, flush=True)
    for ids, group, single in ((stages["clean"], "primary", "questions"),
                               (stages["dual"], "original", "original_questions"),
                               (list(first.values()), "first", None),
                               (strict, "strict_frames", "strict_questions")):
        units = [[(i, 0), (i, 1)] for i in ids]
        check_table(rows, choices, units, summary[group], group == "primary")
        if single:
            check_table(rows, choices, [[q] for g in units for q in g], summary[single])
    crossed = [[(i, j) for i in p for j in range(2)] for p in pairs]
    check_table(rows, choices, crossed, summary["strict"])
    cap = Path((pilot/"capture2.path").read_text().strip())
    prompts, bank, _, slot, truth, *_ = check_inputs(pilot/"in", cap)
    saved = json.loads((root/"replay/observations.json").read_bytes())
    auto = {}
    for n, v in enumerate(saved):
        i, j = v["index"]
        require(prompts[n]["file"] == rows[i]["file"] and j == slot[n]
                and truth[n] == rows[i]["gold"][j], "query index")
        s, h = bank["S"][n, 2], bank["H"][n, 2]
        verify_counts(v["measurements"], bank["B"][n, :2], (*variants(s), s & h, s | h))
        d = choose(v["measurements"], rows[i], j, "RCVSIU")
        d.update({k: choices[i, j][k] for k in "BPH"})
        require(d == v["decisions"], "saved decision")
        auto[i, j] = d
    require(len(auto) == 42, "auto population")
    check_table(rows, auto, [[q] for q in auto], replay["queries"])
    check_table(rows, auto, [[(i, 0), (i, 1)] for i, j in auto if j == 1], replay["doubles"])
    limits = {k: ceiling(rows, auto, auto, k) for k in ("BS", "BRCVS")}
    result = dict(primary=MAIN, replay=PILOT, geometry_frames=len(sampled), geometry_queries=reviewed,
                  decisions=len(choices)*6, replayed=len(auto)*6, intervals=len(summary["primary"]["changes"]),
                  hindsight=limits)
    dump(out, result)
    print(out.resolve(), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=7, type=Path)
    run(*p.parse_args().paths)
