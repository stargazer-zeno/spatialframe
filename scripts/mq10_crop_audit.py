"""Check sealed P0 crop logits and diagnose order sensitivity, without inference.

Run python scripts/mq10_crop_audit.py INPUT PLAN RUNS NEW_JSON from the root.
RUNS contains one scored directory per model name. Only aggregates are exported.
The two-question assignment is post hoc and is never used for the P0 gate.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from mq8_data import checked, digest, dump
from mq10_crops import CONDITIONS, REVISIONS, verified


def diagnose(pairs, two_questions):
    """Each frame maps target index to two (A, B) score vectors in display order."""
    stats = Counter()
    assignment = Counter()
    for frame in pairs:
        assert (set(frame) == {0, 1} if two_questions else len(frame) == 1)
        margins = {}
        for target, outputs in frame.items():
            assert target in (0, 1) and len(outputs) == 2
            for order, scores in enumerate(outputs):
                assert len(scores) == 2 and all(map(math.isfinite, scores))
                correct = target ^ order
                margin = scores[correct] - scores[1 - correct]
                margins[target, order] = margin
                stats["order_" + str(order)] += margin > 0
                stats["individual_ties"] += margin == 0
            u, v = margins[target, 0], margins[target, 1]
            stats["hit"] += u + v > 0
            stats["ties"] += u + v == 0
            stats["both"] += min(u, v) > 0
            stats["both_wrong"] += max(u, v) < 0
            stats["changed"] += u * v < 0
            for token in (0, 1):
                stats["fixed_" + "AB"[token]] += all(s[token] > s[1-token] for s in outputs)
        if two_questions:
            means = [sum(margins[t, i] for i in (0, 1)) for t in (0, 1)]
            stats["strict"] += min(margins.values()) > 0
            stats["joint"] += min(means) > 0
            stats["neither"] += max(means) < 0
            stats["same_crop"] += means[0] * means[1] < 0
            # Gold assignment utility minus swapped utility. One hand per object
            # is privileged information. A shared crop or letter offset cancels.
            deltas = [margins[0, i] + margins[1, i] for i in (0, 1)]
            assignment["sum_positive"] += sum(deltas) > 0
            assignment["sum_tied"] += sum(deltas) == 0
            assignment["positive_in_both_orders"] += min(deltas) > 0
            assignment["negative_in_both_orders"] += max(deltas) < 0
    assert stats["fixed_A"] + stats["fixed_B"] == stats["changed"]
    return dict(stats), dict(assignment)


def audit(src, plan, runs):
    rows, jobs = verified(src, plan)
    truth = checked(src, "labels.jsonl", "seal.json")
    assert len(rows) == len(truth) == 40 and len(jobs) == 240
    for r, t in zip(rows, truth):
        assert (r["id"], r["sha"]) == (t["id"], t["pair"])
    result = {}
    for model, revision in REVISIONS.items():
        run = runs / model
        seal = json.loads((run / "seal.json").read_bytes())
        assert seal["n"] == len(jobs)
        assert seal["files"]["config.json"] == digest(run / "config.json")
        config = json.loads((run / "config.json").read_bytes())
        assert (config["model"], config["revision"]) == (model, revision)
        assert config["jobs"] == digest(plan / "jobs.jsonl")
        logits = checked(run, "logits.jsonl", "seal.json")
        assert len(logits) == len(jobs)
        scores, images = {}, {}
        for j, v in zip(jobs, logits):
            key = j["id"], j["condition"], j["order"]
            assert key == (v["id"], v["condition"], v["order"]) and key not in scores
            scores[key] = v["ab"]
            images[key] = j["hashes"][::-1] if j["order"] else j["hashes"]
        metrics = json.loads((run / "metrics.json").read_bytes())
        for source, n in (("mirror", 10), ("visor", 15)):
            for mode in CONDITIONS:
                frames = defaultdict(dict)
                views = {}
                for t in truth:
                    if t["source"] != source:
                        continue
                    pair, target = t["pair"], t["target"]
                    assert target not in frames[pair]
                    keys = [(t["id"], mode, i) for i in (0, 1)]
                    for key in keys:
                        assert images[key] == views.setdefault(pair, images[key])
                    frames[pair][target] = [scores[k] for k in keys]
                assert len(frames) == n
                s, matched = diagnose(frames.values(), source == "visor")
                original = metrics[source][mode]
                assert original["by_order"] == [s["order_0"], s["order_1"]]
                assert all(original[k] == s[k] for k in s if k in original)
                original["fixed_letter"] = {a: s["fixed_" + a] for a in "AB"}
                if matched:
                    original["same_crop_after_averaging"] = s["same_crop"]
                    original["posthoc_one_to_one"] = matched
        result[model] = metrics
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "plan", "runs", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    dump(args.output, audit(args.source, args.plan, args.runs))
