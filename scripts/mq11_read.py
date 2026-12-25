"""Score sealed single-window predictions against P0 training diagnostics.

From the repo root run mq11_read.py MQ8 P0 SINGLE OUTPUT_JSON.
SINGLE contains plan/ and gpu/<model>/. Masks enter only the final breakdown.
"""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path

from mq8_data import checked, digest, dump, read
from mq10_crops import CONDITIONS, REVISIONS
from mq10_diagnostics import raster, windows
from mq10_evidence import dual
from mq11_single import PREFIX, verified_plan


def choices(jobs, raw):
    if len(jobs) != len(raw):
        raise ValueError("incomplete predictions")
    scores = defaultdict(dict)
    for i, (job, row) in enumerate(zip(jobs, raw)):
        key = job["id"], job["kind"], job["condition"]
        side = job["side"]
        yes, no = row["yn"]
        if row["index"] != i or side in scores[key] or not isfinite(yes-no):
            raise ValueError("invalid logit, duplicate or reordered prediction")
        scores[key][side] = yes-no
    out = {}
    for key, pair in scores.items():
        if set(pair) != {0, 1}:
            raise ValueError("missing window")
        out[key] = None if pair[0] == pair[1] else int(pair[1] > pair[0])
    return out


def compare(a, b):
    assert a.keys() == b.keys()
    both = sum(v and b[k] for k, v in a.items())
    return dict(n=len(a), both=both, contact_only=sum(a.values())-both,
                visible_only=sum(b.values())-both,
                neither=len(a)-sum(a.values())-sum(b.values())+both)


def outcome(pred, labels, kind, mode):
    pairs, hits = defaultdict(list), {}
    for t in labels:
        i = t["id"]
        p = pred[i, kind, mode]
        hits[i] = p == t["target"]
        pairs[t["pair"]].append((p, t["target"]))
    x = dict(n=len(hits), hit=sum(hits.values()),
             ties=sum(pred[i, kind, mode] is None for i in hits),
             chose_first=sum(pred[i, kind, mode] == 0 for i in hits))
    joint = {}
    if kind != "action":
        same = 0
        for frame, group in pairs.items():
            assert len(group) == 2 and {t for _, t in group} == {0, 1}
            joint[frame] = all(p == t for p, t in group)
            same += group[0][0] is not None and group[0][0] == group[1][0]
        x.update(frames=len(pairs), joint=sum(joint.values()), same=same)
    return x, hits, joint


def visibility_groups(prev, root, labels):
    """Use object masks in the ORIGINAL hand windows after scoring."""
    data = read(prev/"visor/frames.jsonl")
    objects = {data[i]["sha256"]: obj for i, obj in dual(data)}
    qs = {r["id"]:r for r in checked(root/"sample", "public.jsonl", "seal.json")}
    boxes = {j["id"]:j["boxes"] for j in checked(root/"crops", "jobs.jsonl", "seal.json")
             if j["condition"] == "hands" and j["order"] == 0}
    groups = {k:[] for k in ("target_only", "other_only", "both", "neither")}
    for t in labels:
        i, y = t["id"], t["target"]
        obj = objects[t["pair"]][y]
        assert qs[i]["question"] == PREFIX + obj["name"] + "?"
        counts = windows(raster([obj], tuple(qs[i]["size"])), boxes[i])
        a, b = counts[y] > 0, counts[1-y] > 0
        name = ("both" if b else "target_only") if a else ("other_only" if b else "neither")
        groups[name].append(i)
    return groups


def summarize(pred, truth, groups):
    mirror = [t for t in truth if t["source"] == "mirror"]
    visor = [t for t in truth if t["source"] == "visor"]
    result = {}
    for mode in CONDITIONS:
        action, _, _ = outcome(pred, mirror, "action", mode)
        c, ch, cj = outcome(pred, visor, "contact", mode)
        v, vh, vj = outcome(pred, visor, "visible", mode)
        row = dict(mirror=action, contact=c, visible=v, paired_frames=compare(cj, vj),
                   paired_questions=compare(ch, vh))
        if mode == "hands":
            row["object_mask"] = {
                name:compare({i:ch[i] for i in ids}, {i:vh[i] for i in ids})
                for name, ids in groups.items()
            }
        result[mode] = row
    return result


def qualifies(result):
    joint = result["hands"]["contact"]["joint"]
    return (joint >= 8 and joint > result["hands"]["visible"]["joint"]
            and all(joint > result[m]["contact"]["joint"] for m in ("neighbor","wrong")))


def score(previous, root, run):
    jobs, _ = verified_plan(root, run/"plan")
    predictions = {}
    for model, revision in REVISIONS.items():
        out = run/"gpu"/model
        seal = json.loads((out/"seal.json").read_bytes())
        assert seal["n"] == len(jobs) and digest(out/"config.json") == seal["files"]["config.json"]
        cfg = json.loads((out/"config.json").read_bytes())
        assert (cfg["model"], cfg["revision"]) == (model, revision)
        assert cfg["jobs"] == digest(run/"plan/jobs.jsonl")
        assert cfg["code"] == json.loads((run/"plan/seal.json").read_bytes())["code"]
        assert cfg["labels"] == ["Yes", "No"]
        predictions[model] = choices(jobs, checked(out, "logits.jsonl", "seal.json"))
    truth = checked(root/"sample", "labels.jsonl", "seal.json")
    visor = [t for t in truth if t["source"] == "visor"]
    assert len(truth) == 40 and len(visor) == 30 and len({t["id"] for t in truth}) == 40
    groups = visibility_groups(previous, root, visor)
    result = {m:summarize(pred, truth, groups) for m, pred in predictions.items()}
    return dict(models=result, screen=all(qualifies(z) for z in result.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["previous", "root", "run", "output"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    metrics = score(args.previous, args.root, args.run)
    dump(args.output, metrics)
    print(args.output.resolve(), "screen", metrics["screen"])
    for m, modes in metrics["models"].items():
        for name, a in modes.items():
            print(m, name, "VISOR contact vs visible /15",
                  a["contact"]["joint"], a["visible"]["joint"],
                  "delta", a["contact"]["joint"] - a["visible"]["joint"],
                  "MirrorQA action /10", a["mirror"]["hit"])
