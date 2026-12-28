"""Construct protected target and equal-shape control masks without HICO answers.

python -B scripts/mq111_geometry.py MQ90 MQ106 MQ110 MQ57 MQ58 MQ60 MQ87 RUN PROMPT_PIN RAW_PIN OUT
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mq8_data import digest, dump, read
from mq58_capture import JOBS
from mq77_inputs import seal, load, VIEWS
from mq77_policy import require
from mq90_replay import VIEWS87
import mq106_capture as sam
from mq106_inputs import POSE
from mq106_read import grid_box
from mq111_queue import rows, PLAN, MASKS, INPUT, BLIND


def masks(folder, raw, pin, capture):
    seal(folder, pin)
    data = seal(raw, capture)
    require(data["inputs"] == pin and data["code"] == digest(Path(sam.__file__)) and
            data["model"] == sam.PINS, "SAM provenance")
    requests = load(folder/"prompts.json")
    records = load(raw/"records.json")
    values = sam.unpack(raw/"masks.bin", records)
    for v, d, a in zip(requests, records, values, strict=True):
        require(v["sha"] == d["sha"] and d["size"] == d["grid"][::-1], "mask grid")
        yield (v["sha"], tuple(v["box"])), a.astype(bool)


def protect(size, person, points, hands):
    """Conservative union of hand rectangles, wrist disks and rendered outlines."""
    w, h = size
    canvas = Image.new("L", (w, h))
    draw = ImageDraw.Draw(canvas)
    for box in hands:
        draw.rectangle(tuple(box), fill=1)
    hand = np.asarray(canvas).astype(bool)
    radius = min(.40*math.dist(*points), max(5, .04*min(w, h)))
    for x, y in points:
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=1)
    x, y, u, v = person
    draw.rectangle((x, y, min(u, w-1), min(v, h-1)), outline=1, width=max(1, round(min(w, h)*.005)))
    return hand, np.asarray(canvas).astype(bool)


def translate(mask, blocked, points):
    """Find a disjoint translation in the same nearest-wrist cell. No wrapping."""
    import cv2
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    left, top = xx.min(), yy.min()
    tile = mask[top:yy.max()+1, left:xx.max()+1]
    corr = cv2.matchTemplate(blocked.astype(np.uint8), tile.astype(np.uint8), cv2.TM_CCORR)
    y, x = np.nonzero(corr < .5)
    dx, dy = x-left, y-top
    u, v = xx.mean(), yy.mean()
    origin = np.array([math.hypot(u-a, v-b) for a, b in points])
    moved = np.stack([np.hypot(u+dx-a, v+dy-b) for a, b in points])
    keep = np.flatnonzero(moved.argmin(0) == origin.argmin())
    if not len(keep):
        return None
    delta = moved-origin[:, None]
    cost = (delta**2).sum(0)
    shift = dx**2+dy**2
    j = keep[np.lexsort((x[keep], y[keep], shift[keep], cost[keep]))[0]]
    c = np.zeros_like(mask)
    c[yy+dy[j], xx+dx[j]] = True
    require(not (c & blocked).any() and c.sum() == mask.sum(), "invalid control")
    span = math.dist(*points)
    return c, dict(dx=int(dx[j]), dy=int(dy[j]), shift=math.sqrt(shift[j])/span,
                   drift=float(abs(delta[:, j]).max()/span), matches=len(keep))


def intervene(rect, seg, hand, protected, points, sufficient):
    inside = seg & rect
    t = inside & ~protected
    stats = dict(full=int(seg.sum()), inside=int(inside.sum()), hand=int((inside & hand).sum()),
                 retained=int(t.sum()))
    if not sufficient:
        return dict(stats, status="hands"), None
    if not t.any():
        return dict(stats, status="empty"), None
    moved = translate(t, protected | seg | rect, points)
    if moved is None:
        return dict(stats, status="layout"), None
    c, meta = moved
    return dict(stats, status="paired", **meta), np.stack([t, c])


def run(prev, old, frozen, source, jobs, transfer, crossed, run_dir, pin, raw, out):
    import cv2
    cv2.setNumThreads(1)
    reference = dict(masks(old/"hico", old/"hico_raw", INPUT, MASKS))
    updated = dict(masks(run_dir/"new", run_dir/"new_raw", pin, raw))
    common = reference.keys() & updated.keys()
    repeated, = common
    require(np.array_equal(reference[repeated], updated[repeated]) and
            len(reference) == 244 and len(updated) == 24 and
            seal(run_dir/"new", pin)["coverage"]["protocol"] == digest(PLAN), "control")
    reference.update(updated)
    first = load(jobs/"geometry/jobs.json", JOBS)
    others = load(transfer/"blind/views.json", VIEWS[1])+load(crossed/"panel/views.json", VIEWS87)
    people = {r["sha"]: r["person"] for r in first+others}
    joints = [p for folder, sha in zip((source, transfer, crossed), POSE, strict=True)
              for p in load(folder/"pose/joints.json", sha)]
    hand_pin = seal(frozen/"blind", BLIND)["hand"]
    seal(frozen/"hands_raw", hand_pin)
    hands = {v["sha"]: v["boxes"] for v in read(frozen/"hands_raw/raw.jsonl")}
    out.mkdir()
    table = []
    with (out/"pairs.bin").open("xb") as f:
        for i, im, c, prompt, k in rows(prev, old, frozen):
            sha = im["sha"]
            a = reference[sha, tuple(prompt["box"])]
            w, h = im["size"]
            require(joints[i]["sha"] == sha and a.shape == (h, w), "input order")
            wrists = [p[:2] for p in joints[i]["joints"][9:11]]
            points = sorted(wrists)
            pose = c["regions"]["pose"]
            active = bool(pose)
            hand, guard = protect((w, h), people[sha], points, pose+hands.pop(sha))
            rect = grid_box((w, h), prompt["box"]).astype(bool)
            meta, pair = intervene(rect, a, hand, guard, points, active)
            table.append(dict(i=i, sha=sha, name=im["name"], size=im["size"], rank=k,
                              points=points, person=people[sha], h=1 if points == wrists else -1,
                              vote=c["votes"]["wrist"][k], **meta))
            if pair is not None:
                f.write(np.packbits(pair).tobytes())
    require(not hands and len(table) == 244, "coverage")
    dump(out/"paired.json", table)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PLAN), choices=BLIND,
         masks=[MASKS, raw], prompts=pin, hands=hand_pin, poses=POSE, repeat=True,
         files={n: digest(out/n) for n in ("paired.json", "pairs.bin")}))
    print("matched old mask", sum(t["status"] == "paired" for t in table), digest(out/"seal.json"))


def pairs(folder, pin):
    receipt = seal(folder, pin)
    require(receipt["code"] == digest(Path(__file__)) and receipt["plan"] == digest(PLAN), "geometry")
    data = (folder/"pairs.bin").read_bytes()
    offset = 0
    for r in load(folder/"paired.json"):
        if r["status"] == "paired":
            w, h = r["size"]
            n = (w*h*2+7)//8
            pair = np.unpackbits(np.frombuffer(data, np.uint8, n, offset), count=w*h*2).reshape(2, h, w)
            require(np.all(pair.sum((1, 2)) == r["retained"]) and not (pair[0] & pair[1]).any(), "pair")
            yield r, pair.astype(bool)
            offset += n
    require(offset == len(data), "extra mask bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "prev old frozen source jobs transfer crossed run_dir pin raw out".split():
        cli.add_argument(name, type=str if name in ("pin", "raw") else Path)
    run(*vars(cli.parse_args()).values())
