"""Execute the pre-scoring two-hand rule without opening any old mask or vote.

python -B scripts/mq108_live.py plan RUN MQ107 NAME_PIN OBJ_PIN NEW
python -B scripts/mq108_live.py finish PLAN PLAN_PIN CAPTURE RAW_PIN NEW
Capture with mq106_capture.py on PLAN/sam only, after sealing the selected requests.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_geometry import dilation, measure, decision
from mq106_inputs import save
from mq106_read import human_box, contact
import mq106_capture as capture
from mq107_read import center, select
from mq107_support import support
from mq108_inputs import detections
from mq108_read import HAND, ARM, ROUTE, proposals


def before(obj, local, kernel):
    """Independently derive the call from the detected rectangle, without SAM features."""
    import math
    if obj is None or not local:
        return False, 0
    stats = measure([human_box(h) for h in local], [human_box(obj)], kernel)
    left, right = [math.dist(center(obj), center(h)) for h in local]
    delta = (left-right)/1920
    tie = 0 if abs(delta) <= 1e-10 else (1 if delta > 0 else -1)
    values = stats["values"][0]
    return all(values[1:]), decision(stats["den"], values, tie)


def plan(run, previous, names, det, out):
    import cv2
    cv2.setNumThreads(1)
    images, objects, _ = detections(run/"names", names, run/"objects2_raw", det)
    hands = proposals(previous, "hand", HAND)
    arms = proposals(previous, "arm", ARM)
    waiting, table = [], []
    kernel = dilation()
    for i, (im, obj, h, a) in enumerate(zip(images, objects, hands, arms, strict=True)):
        require(im["sha"] == obj["sha"] == h["sha"] == a["sha"], "photo")
        rect = obj["boxes"][0] if obj["boxes"] else None
        local, _ = select(h["boxes"])
        boxes = [support(b, local[1-j], h["boxes"], a["boxes"])["A"] for j, b in enumerate(local)]
        ask, base = before(rect, local, kernel)
        table.append(dict(sha=im["sha"], target=rect, local=local, boxes=boxes, base=base, ask=ask))
        if ask:
            waiting.append((dict(sha=im["sha"], file=im["file"], box=rect), dict(i=i)))
    out.mkdir()
    save(out/"sam", "visor", waiting, dict(rule=digest(ROUTE), photos=len(table), names=names, det=det))
    dump(out/"queue.json", table)
    dump(out/"seal.json", dict(rule=digest(ROUTE), code=digest(Path(__file__)),
              files={p: digest(out/p) for p in ("queue.json", "sam/seal.json")}))
    print(out.resolve(), "calls", len(waiting), "of", len(table))


def finish(folder, pin, raw, raw_pin, out):
    import cv2
    cv2.setNumThreads(1)
    meta = seal(folder, pin)
    require(meta["code"] == digest(Path(__file__)) and meta["rule"] == digest(ROUTE), "plan")
    info = seal(raw, raw_pin)
    sam = meta["files"]["sam/seal.json"]
    seal(folder/"sam", sam)
    require(info["inputs"] == sam and info["model"] == capture.PINS and
            info["code"] == digest(Path(capture.__file__)), "capture")
    table = load(folder/"queue.json")
    prompts = load(folder/"sam/prompts.json")
    records = load(raw/"records.json")
    masks = capture.unpack(raw/"masks.bin", records)
    by_photo = {}
    for req, r, m in zip(prompts, records, masks, strict=True):
        require(req["sha"] == r["sha"], "result order")
        by_photo[r["sha"]] = (req["box"], m)
    decisions = []
    for item in table:
        slot = item["base"]
        if item["ask"]:
            box, m = by_photo.pop(item["sha"])
            require(box == item["target"], "target")
            slot = contact(box, item["local"], m)["votes"]["S"]
        output = item["boxes"][(slot+1)//2] if slot else None
        decisions.append(dict(sha=item["sha"], target=item["target"], slot=slot, hand=output, ask=item["ask"]))
    require(not by_photo and len(decisions) == 764, "consumption")
    out.mkdir()
    dump(out/"votes.json", decisions)
    dump(out/"seal.json", dict(plan=pin, raw=raw_pin, stats=info["stats"],
              files={"votes.json": digest(out/"votes.json")}))
    print(out.resolve(), len(decisions), digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "finish"))
    parser.add_argument("values", nargs=5)
    args = parser.parse_args()
    a = args.values
    if args.mode == "plan":
        plan(Path(a[0]), Path(a[1]), a[2], a[3], Path(a[4]))
    else:
        finish(Path(a[0]), a[1], Path(a[2]), a[3], Path(a[4]))
