"""Rebuild MQ127 outputs from the raw detector history and PT mask records.

python -B scripts/mq127_audit.py RUN PIN MQ108 MQ109 MQ126 MQ106 MQ88 MQ105 NEW_JSON
Post-score verification uses independent NMS assignment, OpenCV bounds and
direct IoU tests. Export only aggregate transition diagnostics.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_check import hit
from mq108_inputs import detections
from mq109_check import overlap, pool
from mq109_select import NAMES, OBJECTS
from mq125_score import REPORT
import mq127_score as scoring

KEYS = ("PT", "W5", "M", "Q", "F")


def rebuild_cluster(det, noun, rank):
    """Walk pre-sorted proposals, comparing only to the prefix already retained."""
    candidates = []
    for row in det["raw"]:
        if row["label"].lower().strip() == noun and row["score"] > .25:
            b = np.clip(row["box"], 0, [1920, 1080]*2).tolist()
            if b[2] > b[0] and b[3] > b[1]:
                candidates.append((-row["score"], b))
    keep = det["boxes"]
    members, scores = [], []
    count = 0
    for neg, b in sorted(candidates):
        j = next((i for i in range(count) if overlap(keep[i], b) >= .7), None)
        if j is None:
            require(keep[count] == b, "NMS mismatch")
            j = count
            count += 1
        if j == rank:
            members.append(b)
            scores.append(-neg)
    require(count == len(keep), "retained count")
    if rank is None:
        require(not members and not keep, "missing prompt")
        return None, 0
    return (members[0] if len(members) == 1 else
            np.average(members, axis=0, weights=scores).tolist()), len(members)


def rectangle(buf):
    import cv2
    mask = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="big").reshape(270, 480)
    x, y, w, h = cv2.boundingRect(mask)
    return [4*x, 4*y, 4*(x+w), 4*(y+h)] if w*h else None


def rebuild(det, noun, r, a, record, bank):
    i, slot, cost = a["PT"]
    j, w, fee = a["W5"]
    require((slot, cost) == (w, fee) and record["slot"] == slot and record["cost"] == cost, "hand or fee")
    orig = det["boxes"][i] if i is not None else None
    new, n = rebuild_cluster(det, noun, i)
    mask = rectangle(bank.pop((r["sha"], tuple(orig)))) if cost else None
    grid = [x//4*4 for x in orig[:2]]+[-(-x//4)*4 for x in orig[2:]] if mask else orig
    boxes = dict(PT=orig, W5=det["boxes"][j] if j is not None else None, M=mask or orig, Q=grid, F=new)
    for k, b in boxes.items():
        reported = record["boxes"][k]
        require((b is None and reported is None) or (b is not None and reported is not None and
                np.allclose(b, reported, rtol=0., atol=1e-9)), "coordinates")
    return boxes, n


def verify(groups, lookup, panel):
    hand = [all(q in lookup and lookup[q]["hand"] for q in g) for g in groups]
    obj = {k: [all(q in lookup and lookup[q]["iou"][k] >= .5 for q in g) for g in groups] for k in KEYS}
    joint = {k: [x and h for x, h in zip(obj[k], hand)] for k in KEYS}
    for k in KEYS:
        require(panel["hits"][k] == dict(hand=sum(hand), object=sum(obj[k]), joint=sum(joint[k])), "hits")
    for key, report in panel["changes"].items():
        after, before = key.split("-")
        for metric, values in (("object", obj), ("joint", joint)):
            delta = np.asarray(values[after], int)-np.asarray(values[before], int)
            check = report[metric]
            require((int(sum(delta > 0)), int(sum(delta < 0)), int(sum(delta))) ==
                    (check["gain"], check["loss"], check["net"]), "paired changes")


def transitions(data, k):
    changed = [r for r in data if r["hand"] and (r["iou"]["PT"] >= .5) != (r["iou"][k] >= .5)]
    shifts = [r["iou"][k]-r["iou"]["PT"] for r in changed]
    return dict(n=len(changed), mean_shift=float(np.mean(shifts)) if shifts else None,
                min_abs_margin=min((abs(r["iou"][t]-.5) for r in changed for t in ("PT", k)), default=None),
                also_changed_W5=sum((r["iou"]["W5"] >= .5) != (r["iou"]["PT"] >= .5) for r in changed))


def main(run, pin, raw, source, previous, prior, registry, pairing, out):
    import cv2
    cv2.setNumThreads(1)
    result = load(run/"results.json", pin)
    require(result["code"] == digest(Path(scoring.__file__)), "version")
    seal(run/"selected", seal(run/"blind", result["pin"])["selected"])
    seal(previous/"selected", scoring.replay.routes.ROUTES)
    seal(previous/"blind", scoring.replay.OUTPUTS)
    seal(prior/"visor", INPUT)
    names, detections_raw, _ = detections(raw/"names", NAMES, raw/"objects2_raw", OBJECTS)
    bank, controls = pool(source, load(source/"results.json", REPORT), raw)
    refs = load(registry/"data/rows.json", REGISTRY)
    pairs = [list(map(tuple, p)) for p in load(pairing/"contact/pairs.json", PAIR)]
    files = [previous/"selected/routes.json", previous/"blind/outputs.json", run/"blind/outputs.json",
             prior/"visor/prompts.json", prior/"visor/join.json"]
    data, hist = {}, Counter()
    for d, name, r, a, z, gt, link in zip(detections_raw, names, *map(load, files), strict=True):
        require(d["sha"] == name["sha"] == r["sha"] == a["sha"] == z["sha"] == gt["sha"], "alignment")
        boxes, n = rebuild(d, name["noun"], r, a, z, bank)
        hist[str(n)] += 1
        i, j = q = link["i"], link["j"]
        slot = z["slot"]
        correct = bool(slot) and hit(r["regions"]["same"][int(slot == 1)], link["hands"], refs[i]["gold"][j])
        data[q] = dict(hand=correct, cost=z["cost"], iou={k: overlap(b, gt["box"]) if b else 0.
                       for k, b in boxes.items()}, pool=any(overlap(b, gt["box"]) >= .5 for b in d["boxes"]))
    verify(pairs, data, result["pairs"])
    verify([(q,) for g in pairs for q in g], data, result["queries"])
    paid = [r for r in data.values() if r["cost"]]
    require(len(data) == 764 and len(paid) == 320 and len(bank) == 992-320, "support")
    absent = [r for r in data.values() if r["hand"] and not r["pool"]]
    require(len(absent) == 99 and sum(r["cost"] for r in absent) == result["detail"]["absent"]["paid"], "absent")
    for k in KEYS:
        require(sum(r["iou"][k] >= .5 for r in absent) == result["detail"]["absent"]["joint"][k], "recovered")
        require(abs(np.mean([v["iou"][k] for v in paid])-result["paid"][k]["mean_iou"]) < 1e-12, "continuous")
    verified = dict(results=pin, cluster_sizes=hist, frames=len(data), coordinates=len(data)*len(KEYS),
                    controls=controls, requests=len(paid), no_candidate=len(absent),
                    posthoc_changes={k: transitions(data.values(), k) for k in ("M", "Q", "F")})
    dump(out, verified)
    print(verified)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "pin", "raw", "source", "previous", "prior", "registry", "pairing", "out"):
        cli.add_argument(field, type=str if field == "pin" else Path)
    main(**vars(cli.parse_args()))
