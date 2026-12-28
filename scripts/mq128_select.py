"""Reconstruct MQ110 HICO choices and seal F and W5 before label access.

python -B scripts/mq128_select.py MQ90 CAPTURE MQ110 MQ57 MQ60 MQ87 NEW
Reads detector, pose and pre-score records only. No reference boxes or answers.
"""
import argparse
from pathlib import Path
from math import isfinite
from mq8_data import digest, dump, read
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation
from mq90_inputs import route, SIZES
from mq90_rules import vote
from mq106_inputs import DINO, IMAGES, POSE
from mq109_select import gap2
import mq110_select as old
from mq126_routes import weights
from mq127_routes import fuse

OLD = "6fb3a8667fd4983548e68585acf751b6ee94a81a56f600ce6eb3305998be763a"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq128_hico/protocol.md"
KEYS = ("Top", "P", "F", "W5")


def clusters(raw, name, size):
    """MQ127 grouping in the original, variable HICO image sizes."""
    candidates = []
    require(len(size) == 2 and min(size) > 0, "size")
    for d in raw:
        c = d["score"]
        require(isfinite(c) and 0 <= c <= 1 and all(map(isfinite, d["box"])), "detection")
        if c <= .25 or d["label"].strip().lower() != name.replace("_", " "):
            continue
        b = [max(0., min(x, limit)) for x, limit in zip(d["box"], size*2, strict=True)]
        if b[0] < b[2] and b[1] < b[3]:
            candidates.append((-c, b))
    groups = []
    for neg, b in sorted(candidates):
        for g in groups:
            if iou(g[0][1], b) >= .7:
                g.append((-neg, b))
                break
        else:
            groups.append([(-neg, b)])
    return groups


def rerank(picks, votes, support):
    """Only an independently matching nonzero wrist vote permits a change."""
    p = picks["P"]
    if p is None or not support or not votes or not votes[p]:
        return p, 0
    require(len(support) == len(votes), "vote dimensions")
    alt = [j for j in sorted(set(picks.values())) if j != p and votes[j] == votes[p]]
    return max([p]+alt, key=lambda j: support[j]), len(alt)


def choose(image, raw, pose, record, prior, kernel):
    sha, size, name = image["sha"], image["size"], image["name"]
    require(sha == raw["sha"] == pose["sha"] == record["sha"] == prior["sha"], "alignment")
    boxes, confidence = old.recover(raw, name, size)
    groups = clusters(raw["raw"], name, size)
    require(boxes == [g[0][1] for g in groups] == record["boxes"] and confidence == prior["scores"], "boxes")
    points = pose["joints"]
    state, h = route(points[9:11], size)
    require(state == record["state"] and record["top"] == (0 if boxes else None)
            and (not boxes or confidence.count(confidence[0]) == 1), "top or pose")
    enabled = state == 3 and bool(boxes)
    hands = old.pose_boxes(points, size) if enabled else []
    votes = [vote([p[:2] for p in points[9:11]], b) for b in boxes] if enabled else []
    picks = old.rank(boxes, confidence, hands, size, kernel)
    require(enabled == prior["enabled"] and hands == prior["regions"]["pose"]
            and picks == prior["picks"]["pose"] and votes == prior["votes"]["wrist"] == record["votes"],
            "MQ110 reproduction")
    support = []
    if hands:
        features = [dict(P=c/(1+min(gap2(hand, b) for hand in hands)))
                    for b, c in zip(boxes, confidence, strict=True)]
        support = weights(boxes, features)
    p = picks["P"]
    j, available = rerank(picks, votes, support)
    coords = dict.fromkeys(KEYS)
    if boxes:
        coords.update(Top=boxes[0], P=boxes[p], F=fuse(groups[p]), W5=boxes[j])
    slot = votes[p] if votes else 0
    require(not votes or slot == votes[j], "side drift")
    return dict(sha=sha, name=name, state=state, h=h, p=p, w=j, boxes=coords,
                top=record["S"], slot=slot, eligible=bool(hands and slot),
                candidates=len(boxes), alternatives=available,
                cluster=len(groups[p]) if boxes else 0)


def coverage(rows):
    return dict(n=len(rows), groups=len({r["name"] for r in rows}),
                detections=sum(bool(r["candidates"]) for r in rows),
                wrists=sum(r["state"] == 3 for r in rows),
                enabled=sum(bool(r["slot"]) for r in rows), fallback=sum(not r["slot"] for r in rows),
                pose=sum(r["eligible"] for r in rows),
                multiple=sum(r["eligible"] and r["candidates"] > 1 for r in rows),
                alternative=sum(r["alternatives"] > 0 for r in rows),
                w5=sum(r["p"] != r["w"] for r in rows),
                fused=sum(r["boxes"]["P"] != r["boxes"]["F"] for r in rows),
                fused_wrist=sum(bool(r["slot"]) and r["boxes"]["P"] != r["boxes"]["F"] for r in rows))


def main(automatic, capture, previous, source, transfer, crossed, out):
    import cv2
    cv2.setNumThreads(1)
    arch = seal(automatic/"replay", DINO)
    seal(capture, arch["capture"])
    meta = seal(previous/"blind", OLD)
    require(meta["objects"] == arch["capture"] and meta["selector"] == digest(Path(old.__file__))
            and meta["poses"] == list(POSE) and meta["replay"] == DINO, "archive")
    images = load(automatic/"requests.json", IMAGES)
    raw = read(capture/"raw.jsonl")
    joints = [j for folder, pin in zip((source, transfer, crossed), POSE, strict=True)
              for j in load(folder/"pose/joints.json", pin)]
    prior = load(previous/"blind/choices.json")
    records = load(automatic/"replay/decisions.json")
    kernel = dilation()
    rows = [choose(*entry, kernel) for entry in zip(images, raw, joints, records, prior, strict=True)]
    require(len(rows) == len({r["sha"] for r in rows}) == 422, "duplicate")
    panels, pos = {}, 0
    for panel, (n, nouns) in SIZES.items():
        subset = rows[pos:pos+n]
        pos += n
        counts = coverage(subset)
        require(counts["groups"] == nouns, "panel")
        panels[panel] = counts
    out.mkdir()
    dump(out/"routes.json", rows)
    dump(out/"coverage.json", panels)
    dump(out/"seal.json", dict(prior=OLD, auto=DINO, capture=arch["capture"], poses=POSE,
         protocol=digest(PLAN), code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("routes.json", "coverage.json")}))
    print(panels, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    main(*cli.parse_args().paths)
