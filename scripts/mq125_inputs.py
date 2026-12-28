"""Rebuild detector-only VISOR choices and cap the five MQ109 routes.

python -B scripts/mq125_inputs.py MQ107 MQ108 MQ109 NEW
No observed masks, target boxes, contact labels or previous votes are read.
Only coverage.json is aggregate.
"""
import argparse
from pathlib import Path
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation, measure
from mq106_read import human_box
from mq108_inputs import detections
from mq108_live import before
from mq108_read import output_regions, proposals, HAND, ARM
from mq109_select import scores, select, NAMES, OBJECTS, MODES

PLAN = Path(__file__).resolve().parents[1]/"reports/mq125_credit/protocol.md"
PIN = "cc430d661fb6496dfe35770768e486c28468395c1705b4751ff520ef9b065cf5"
LIMIT = 320


def preflight(box, hands, kernel):
    ask, vote = before(box, hands, kernel)
    if not ask:
        return dict(B=vote, ask=False, margin=None)
    obs = measure([human_box(h) for h in hands], [human_box(box)], kernel)
    _, a, b = obs["values"][0]
    return dict(B=vote, ask=True, margin=abs(a/obs["den"][0]-b/obs["den"][1]))


def cap(plans, limit):
    """Use only pre-mask hand coverage terms. Preserve input order on ties."""
    require(limit >= 0, "negative budget")
    waiting = [i for i, r in enumerate(plans) if r["ask"]]
    keep = set(sorted(waiting, key=lambda i: plans[i]["margin"])[:limit])
    return [i in keep for i in range(len(plans))]


def main(hands, old, previous, out):
    import cv2
    cv2.setNumThreads(1)
    seal(previous/"selection", PIN)
    prior = load(previous/"selection/choices.json")
    images, raw, _ = detections(old/"names", NAMES, old/"objects2_raw", OBJECTS)
    local, arms = proposals(hands, "hand", HAND), proposals(hands, "arm", ARM)
    rows = []
    kernel = dilation()
    for img, det, h, a, ref in zip(images, raw, local, arms, prior, strict=True):
        require(img["sha"] == det["sha"] == h["sha"] == a["sha"] == ref["sha"], "image binding")
        regions = output_regions(h["boxes"], a["boxes"])
        boxes = det["boxes"]
        confidence = scores(det, img["noun"])
        selected, _ = select(boxes, confidence, regions["local"], kernel)
        require(selected == ref["selected"] and boxes == ref["boxes"] and regions == ref["regions"]
                and confidence == ref["scores"], "selector drift")
        plans = {}
        for k, j in selected.items():
            box = boxes[j] if j is not None else None
            plans[k] = dict(rank=j, **preflight(box, regions["local"], kernel))
        rows.append(dict(sha=img["sha"], boxes=boxes, regions=regions, plans=plans))
    counts = {}
    for k in MODES:
        rules = [r["plans"][k] for r in rows]
        for rule, flag in zip(rules, cap(rules, LIMIT), strict=True):
            rule["cap"] = flag
        counts[k] = dict(T=sum(x["ask"] for x in rules), C=sum(x["cap"] for x in rules),
                         S=sum(x["rank"] is not None for x in rules))
    obj = [bool(r["boxes"]) for r in rows]
    both = [bool(r["regions"]["local"]) for r in rows]
    report = dict(frames=len(rows), with_object=sum(obj), with_hands=sum(both),
                  with_both=sum(x and y for x, y in zip(obj, both, strict=True)),
                  budget=LIMIT, counts=counts)
    require(len(rows) == 764 and sum(obj) == 680 and report["with_both"] == 665
            and counts["P"]["T"] == LIMIT, "archive scope")
    out.mkdir()
    dump(out/"routes.json", rows)
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PLAN), selection=PIN,
         files={k: digest(out/k) for k in ("routes.json", "coverage.json")}))
    print(report, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=4, type=Path)
    main(*cli.parse_args().paths)
