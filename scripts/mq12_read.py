"""Read sealed frame-switch logits, then attach original training annotations.

From project root run mq12_read.py MQ8 MQ9 P0 RUN NEW_JSON. Requires both
frozen checkpoints' outputs in RUN/gpu/ and RUN/plan/. Export aggregates only.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq10_evidence import mirror
from mq12_frame import CLASSES, PROMPTS, REVISIONS, SUFFIX, inputs


def side(scores):
    a = np.asarray(scores, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("Expected four finite scores")
    margin = np.logaddexp(a[2], a[3]) - np.logaddexp(a[0], a[1])
    return int(margin > 0) if margin != 0 else None


def load_predictions(items, run):
    plan = run/"plan"
    jobs = checked(plan, "jobs.jsonl", "seal.json")
    marker = json.loads((plan/"seal.json").read_bytes())
    assert marker["n"] == len(jobs) == 1904
    specs = {}
    for key, r in items.items():
        for bg in (["photo"] if r["group"] == "pilot" else ["photo", "gray"]):
            for target in (0, 1):
                for frame in ("image", "body"):
                    specs[key, bg, target, frame] = PROMPTS[frame] + SUFFIX
    pixels = {}
    for j in jobs:
        key = (j["id"], j["bg"], j["target"], j["frame"])
        assert specs.pop(key) == j["prompt"]
        assert pixels.setdefault(key[:3], j["pixel"]) == j["pixel"]
    assert not specs
    result = {}
    for name, revision in REVISIONS.items():
        root = run/"gpu"/name
        seal = json.loads((root/"seal.json").read_bytes())
        assert digest(root/"config.json") == seal["files"]["config.json"]
        cfg = json.loads((root/"config.json").read_bytes())
        assert cfg["jobs"] == digest(plan/"jobs.jsonl") and cfg["code"] == marker["code"]
        assert cfg["model"] == name and cfg["revision"] == revision and cfg["labels"] == CLASSES
        logits = checked(root, "logits.jsonl", "seal.json")
        assert seal["n"] == len(jobs) == len(logits)
        pred = {}
        for i, (job, ans) in enumerate(zip(jobs, logits)):
            assert i == ans["index"]
            pred[job["id"], job["bg"], job["target"], job["frame"]] = side(ans["scores"])
        result[name] = pred
    return result


def labels(mq8, views, p0, items):
    truth = {}
    for split in ("pilot", "fixed"):
        src = views/split
        for seal in ("labels", "inputs", "pose"):
            assert json.loads((src/(seal+".seal.json")).read_bytes())["source"] == digest(src/"pairs.json")
        for row in checked(src, "sides.jsonl", "labels.seal.json"):
            key = row["id"]
            assert key not in truth and items[key]["group"] == split
            assert row["left"] in (0, 1) and row["lag_us"] <= 3000
            truth[key] = dict(row, person=row["session"].split("-")[0], split=split)
    rows = checked(mq8, "public.jsonl", "inputs.seal.json")
    pts = checked(mq8, "regions.jsonl", "pose.seal.json")
    original = {rows[i]["sha"]:(target, ("left","right").index(body), pts[i]["points"])
                for i, target, body, _ in mirror(mq8, rows, pts)}
    for t in checked(p0/"sample", "labels.jsonl", "seal.json"):
        if t["source"] == "mirror":
            key = t["id"]
            target, body, points = original[t["pair"]]
            assert items[key]["sha"] == t["pair"] and items[key]["points"] == points
            assert t["target"] == target and key not in truth
            truth[key] = dict(split="mirror", left=body ^ target, action=target)
    assert truth.keys() == items.keys()
    return truth


def per_image(pred, key, row, bg):
    # target is the horizontal order of the red point. left is the horizontal
    # index of the subject's anatomical left hand, never given to the model.
    raw = {f:[pred[key, bg, i, f] for i in (0, 1)] for f in ("image","body")}
    want = {"image":[0, 1], "body":[row["left"], 1-row["left"]]}
    hits = {f:[a == b for a, b in zip(raw[f], want[f])] for f in raw}
    return dict(raw=raw, hits=hits, **row)


def totals(rows):
    out = {"n":len(rows)}
    for f in ("image","body"):
        out[f] = dict(
            singles=sum(sum(r["hits"][f]) for r in rows),
            both=sum(all(r["hits"][f]) for r in rows),
            ties=sum(r["raw"][f].count(None) for r in rows),
            constant=sum(r["raw"][f] in ([0,0], [1,1]) for r in rows))
    out.update(four=sum(all(r["hits"]["image"] + r["hits"]["body"]) for r in rows),
               image_only=sum(all(r["hits"]["image"]) and not all(r["hits"]["body"]) for r in rows),
               body_only=sum(all(r["hits"]["body"]) and not all(r["hits"]["image"]) for r in rows),
               follows_screen=sum(r["raw"]["body"] == [0,1] for r in rows),
               reverses_screen=sum(r["raw"]["body"] == [1,0] for r in rows),
               screen_rule=sum(r["left"] == 0 for r in rows),
               reverse_rule=sum(r["left"] == 1 for r in rows))
    if rows and "action" in rows[0]:
        out["known_action"] = {
            f:sum(r["hits"][f][r["action"]] for r in rows) for f in ("image","body")}
        out["known_action"]["both"] = sum(
            all(r["hits"][f][r["action"]] for f in ("image","body")) for r in rows)
    return out


def cross_view(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["session"], r["seq"], r["frame"]].append(r)
    n = len(groups)
    paired = dict(pairs=n, image=0, body=0, both=0, all_eight=0, body_flip=0)
    for a, b in groups.values():
        assert a["left"] != b["left"] and a["camera"] != b["camera"]
        successes = 0
        for t in (0, 1):
            # Match the same anatomical hand across the two views.
            i, j = a["left"] ^ t, b["left"] ^ t
            good = {f:a["hits"][f][i] and b["hits"][f][j] for f in ("image","body")}
            for f, hit in good.items():
                paired[f] += hit
            x, y = a["raw"]["body"][i], b["raw"]["body"][j]
            paired["body_flip"] += x is not None and y is not None and x != y
            successes += all(good.values())
        paired["both"] += successes
        paired["all_eight"] += successes == 2
    return paired


def better(stats):
    return stats["image"]["both"] > stats["body"]["both"]


def group_stats(rows, split):
    out = dict(total=totals(rows), agreement=totals([r for r in rows if r["left"] == 0]),
               conflict=totals([r for r in rows if r["left"] == 1]))
    if split == "mirror":
        return out
    out["people"] = []
    for person in sorted({r["person"] for r in rows}):
        part = [r for r in rows if r["person"] == person]
        if split == "fixed":
            assert sum(r["left"] for r in part)*2 == len(part)
            assert len({r["camera"] for r in part}) == 1
        stats = totals(part)
        item = dict(n=len(part), image=stats["image"]["both"],
                    body=stats["body"]["both"], four=stats["four"])
        if split == "pilot":
            item["across"] = cross_view(part)
        out["people"].append(item)
    if split == "pilot":
        out["across"] = cross_view(rows)
    return out


def screen(models):
    fixed = [r["fixed"]["photo"] for r in models.values()]
    assert len(fixed) == 2 and all(len(z["people"]) == 7 for z in fixed)
    count = sum(all(p["image"] > p["body"] for p in pair)
                for pair in zip(*(z["people"] for z in fixed)))
    return dict(shared_people=count, criterion=all(better(z["total"]) for z in fixed) and count >= 5)


def score(mq8, views, p0, run):
    items = inputs(views, p0)
    predictions = load_predictions(items, run)
    truth = labels(mq8, views, p0, items)
    result = {}
    for model, pred in predictions.items():
        result[model] = {}
        for split, n in (("pilot", 304), ("fixed", 76), ("mirror", 10)):
            part = {k:t for k,t in truth.items() if t["split"] == split}
            assert len(part) == n
            group = {}
            for bg in (["photo"] if split == "pilot" else ["photo","gray"]):
                rows = [per_image(pred, k, v, bg) for k,v in part.items()]
                group[bg] = group_stats(rows, split)
            if "gray" in group:
                group["same_body_as_gray"] = sum(
                    pred[k,"photo",t,"body"] == pred[k,"gray",t,"body"]
                    and pred[k,"photo",t,"body"] is not None for k in part for t in (0, 1))
            result[model][split] = group
    return dict(models=result, screen=screen(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("mq8", "views", "p0", "run", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    report = score(args.mq8, args.views, args.p0, args.run)
    dump(args.output, report)
    print(args.output.resolve(), report["screen"])
    for model, groups in report["models"].items():
        for split, views in groups.items():
            for bg in ("photo","gray"):
                if bg in views:
                    d = views[bg]["total"]
                    print(model, split, bg, "images", d["n"], "both image", d["image"]["both"],
                          "both body", d["body"]["both"], "all four", d["four"])
