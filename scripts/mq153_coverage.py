"""Check sealed MQ153 detections and report coverage without reading any QA answers.

python -B scripts/mq153_coverage.py INPUTS INPUT_PIN RAW RAW_PIN NEW_JSON
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump, read
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
from mq109_select import gap2
import mq153_detect as det


def nearest(hands, box):
    a, b = (gap2(h, box) for h in hands)
    return -1 if a < b else 1 if a > b else 0


def coverage(rows, poses, results):
    counts = Counter({k: 0 for k in (
        "images", "raw", "shorter_label", "exact_label", "score_or_label", "empty", "duplicate",
        "retained", "zero", "single", "multiple", "dual", "usable", "pairs", "ambiguous",
        "first_tied", "first_disagrees", "detected_without_dual", "no_detection_without_dual")})
    for req, pose, ans in zip(rows, poses, results, strict=True):
        require(req["sha"] == pose["sha"] == ans["sha"], "join")
        noun = req["noun"]
        boxes, rejected = suppressed(ans["raw"], noun, req["size"])
        require(ans["boxes"] == [list(b) for b in boxes] and ans["rejected"] == rejected,
                "postprocess replay")
        counts.update(rejected)
        counts["images"] += 1
        counts["raw"] += len(ans["raw"])
        for d in ans["raw"]:
            tokens = d["label"].strip().lower().split()
            counts["exact_label"] += int(d["label"].strip().lower() == noun)
            counts["shorter_label"] += int(0 < len(tokens) < len(noun.split())
                                            and set(tokens).issubset(noun.split()))
        counts["retained"] += len(boxes)
        counts["zero" if not boxes else "single" if len(boxes) == 1 else "multiple"] += 1
        hands = pose["boxes"]
        require(len(hands) in (0, 2), "hands")
        if not hands:
            counts["detected_without_dual" if boxes else "no_detection_without_dual"] += 1
            continue
        counts["dual"] += 1
        if not boxes:
            continue
        counts["usable"] += 1
        counts["pairs"] += 2*len(boxes)
        counts["ambiguous"] += int(len(boxes) > 1)
        first, *other = [nearest(hands, b) for b in boxes]
        counts["first_tied"] += int(first == 0)
        counts["first_disagrees"] += int(any(first*v < 0 for v in other))
    require(counts["raw"] == sum(counts[k] for k in ("score_or_label", "empty", "duplicate", "retained")),
            "raw accounting")
    return dict(counts)


def audit(folder, pin, raw, raw_pin, out):
    meta = seal(folder, pin)
    rows = det.requests(folder, pin)
    poses = load(folder/"poses.json")
    receipt = seal(raw, raw_pin)
    require(receipt["inputs"] == pin and receipt["plan"] == digest(det.PLAN)
            and receipt["code"] == digest(Path(det.__file__)) and receipt["metrics"]["calls"] == len(rows)
            and receipt["metrics"]["revision"] == det.REVISION and receipt["metrics"]["seed"] == det.SEED
            and receipt["weights"] == {k: v for k, v in det.WEIGHTS.items() if k.startswith(det.DETECTOR+"/")},
            "receipt")
    counts = coverage(rows, poses, read(raw/"raw.jsonl"))
    print(counts)
    dump(out, dict(inputs=pin, outputs=raw_pin, population=meta["counts"], eligible=meta["eligible"],
                   selected=meta["sample"], noun_count=len({r["noun"] for r in rows}),
                   metrics=receipt["metrics"], coverage=counts, evidence_verified=False))
    print(digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "pin", "raw", "raw_pin", "out"):
        p.add_argument(field, type=str if field.endswith("pin") else Path)
    audit(**vars(p.parse_args()))
