"""Read automatic hand, arm, object and foreground proposals. Seal both policies without labels.

python -B scripts/mq108_read.py RUN MQ107 NAMES_PIN DET_PIN MASK_PIN SAM_PIN NEW
Consult only raw hand and arm detections from MQ107. Do not load given-object votes.
"""
import argparse
import json
from pathlib import Path

from mq8_data import digest, dump
from mq33_routing import suppressed
from mq77_inputs import load, seal
from mq77_policy import require
import mq106_capture as capture
from mq106_read import contact
from mq107_read import select
from mq107_support import support
from mq108_inputs import PLAN, detections

HAND = "338a423e4fe5b71300a39b388866a3bd47e671f748d99a991429632c06c6fc0a"
ARM = "51f8eb73ad969afe162a96706988f8d30d11acca07a1a0f0f21095661bae295d"
ROUTE = PLAN.with_name("routing.md")
OPTIONS = ("local", "same", "arm")
SHAPES = "DBRVS"


def proposals(previous, word, pin):
    root = previous/("hands_raw" if word == "hand" else "arm_raw")
    seal(root, pin)
    items = [json.loads(s) for s in (root/"raw.jsonl").read_text().splitlines()]
    for item in items:
        boxes, err = suppressed(item["raw"], word, (1920, 1080))
        require([list(b) for b in boxes] == item["boxes"] and item["rejected"] == err, "routing")
    return items


def output_regions(hands, arms):
    local, _ = select(hands)
    bare, _ = select(arms)
    combined = [support(h, local[1-i], hands, arms)["A"] for i, h in enumerate(local)]
    return dict(local=local, same=combined, arm=bare)


def decide(target, regions, mask):
    if target is None or not regions:
        return dict(votes=dict.fromkeys(SHAPES, 0))
    require(mask is not None, "unverified foreground")
    obs = contact(target, regions, mask)
    obs["votes"]["D"] = obs["fallback"]
    return obs


def routing(obs):
    """Call SAM only if both candidate hand boxes intersect the dilated object box."""
    if "den" not in obs:
        return dict(eligible=False, ask=False, margin=None)
    _, x, y = obs["values"][0]
    a, b = obs["den"]
    return dict(eligible=True, ask=bool(min(x, y) > 0), margin=abs(x/a-y/b))


def build(run, previous, names, det, mask_pin, sam, out):
    import cv2
    cv2.setNumThreads(1)
    table, raw, stats = detections(run/"names", names, run/"objects2_raw", det)
    root = run/"sam_raw"
    info = seal(root, sam)
    require(info["inputs"] == mask_pin and info["model"] == capture.PINS
            and info["code"] == digest(Path(capture.__file__)), "mask producer")
    meta = seal(run/"masks", mask_pin)
    kind, prompts = capture.prompts(run/"masks", mask_pin)
    cov = meta["coverage"]
    require(kind == "visor" and cov["protocol"] == digest(PLAN) and
            cov["names"] == names and cov["raw"] == det, "automatic prompts")
    records = load(root/"records.json")
    masks = capture.unpack(root/"masks.bin", records)
    by_sha = {}
    for prompt, record, mask in zip(prompts, records, masks, strict=True):
        require(prompt["sha"] == record["sha"] and mask.shape == (270, 480), "mask order")
        by_sha[record["sha"]] = (prompt, mask)
    hands, arms = proposals(previous, "hand", HAND), proposals(previous, "arm", ARM)
    result = []
    for req, obj, h, a in zip(table, raw, hands, arms, strict=True):
        sha = req["sha"]
        require(sha == h["sha"] == a["sha"] == obj["sha"], "photo order")
        target, m = None, None
        if obj["boxes"]:
            target = obj["boxes"][0]
            prompt, m = by_sha.pop(sha)
            require(prompt == dict(sha=sha, file=req["file"], box=target), "first object")
        regions = output_regions(h["boxes"], a["boxes"])
        obs = {k: decide(target, boxes, m) for k, boxes in regions.items()}
        result.append(dict(sha=sha, target=target, regions=regions, obs=obs, route=routing(obs["local"])))
    require(not by_sha and len(result) == 764 and len(records) == cov["selected"], "denominator")
    candidates = [row for row in result if row["route"]["eligible"]]
    k = sum(row["route"]["ask"] for row in candidates)
    order = sorted(candidates, key=lambda x: (x["route"]["margin"], x["sha"]))
    low = {r["sha"] for r in order[:k]}
    for item in result:
        item["route"]["low"] = item["sha"] in low
    out.mkdir()
    dump(out/"votes.json", result)
    dump(out/"seal.json", dict(plan=digest(PLAN), routing=digest(ROUTE), code=digest(Path(__file__)),
              inputs=dict(names=names, objects=det, masks=mask_pin, sam=sam, hands=HAND, arms=ARM),
              capture=dict(detection=stats, segmentation=info["stats"]),
              files={"votes.json": digest(out/"votes.json")}))
    print(out.resolve(), len(result), len(records), len(candidates), k, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("args", nargs=7)
    s = cli.parse_args().args
    build(Path(s[0]), Path(s[1]), *s[2:6], Path(s[6]))
