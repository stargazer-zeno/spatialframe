"""Audit Kim et al., Single-Query BHOI (ECCV 2026), CC BY-NC 4.0, training only.

python -B scripts/mq74_contact.py NEW.json < TRAIN.zip
Use a local archive or a fixed binary stream. Never extracts files.
Outputs aggregate support for side, position and explicitly linked targets.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha1, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

from mq8_data import dump
from mq16_fit import require
from mq74_cells import cells
from mq23_join import iou
from mq31_chains import separate

SIZE = 33784996
BLOB = "8ba1cd0b096336924b6cca3bb8c36bc17e392903"
REV = "c87e7ffb5a34410089527f31782be3e151b78b4b"
MEMBER = "singlequery_bhoi_train.json"
LR = ("left", "right")


def center(box):
    if not box or len(box) != 4 or not all(map(math.isfinite, box)):
        return None
    x, y, width, height = box
    return (x+width/2, y+height/2) if min(width, height) > 0 else None


def xyxy(box):
    if not isinstance(box, list) or len(box) != 4 or not all(map(math.isfinite, box)):
        return None
    l, t, r, b = box
    return ((l+r)/2, (t+b)/2) if r > l and b > t else None


def align(wrists, targets):
    """Compare recorded pairing with the other possible pairing, using only coordinates."""
    a, b = wrists
    x, y = targets
    if x is None or y is None:
        return "missing"
    d = math.dist(a, x)+math.dist(b, y)-math.dist(a, y)-math.dist(b, x)
    return "tie" if abs(d) < 1e-12 else "linked" if d < 0 else "swapped"


def links(p, size, byid, names, flow, matches):
    flow["people"] += 1
    if p["iscrowd"]:
        return []
    pts = p.get("keypoints")
    tags = [p.get(s+"_hand_contact") for s in LR]
    if not all(tag in ("no_contact", "self_contact", "other_person_contact", "object_contact")
               for tag in tags):
        return []
    flow["explicit_both"] += 1
    if "object_contact" not in tags:
        return []
    flow["any_object"] += 1
    if not pts or pts[29] != 2 or pts[32] != 2:
        return []
    wrists = [pts[27:29], pts[30:32]]
    if not all(0 <= x < size[0] and 0 <= y < size[1] for x, y in wrists) or not separate(wrists, size):
        return []
    flow["two_wrists"] += 1
    h = int(wrists[0][0] > wrists[1][0])
    refs, boxes, zones = [], [], []
    for side, s in enumerate(LR):
        if tags[side] != "object_contact":
            continue
        obj = byid.get(p.get(s+"_obj_id"))
        if (not obj or obj.get("iscrowd") or obj.get("is_fake") or obj.get("fake")
                or obj.get("category_id") not in names or not center(obj.get("bbox"))):
            flow["invalid_target"] += 1
            return []
        name = names[obj["category_id"]]
        state = str(p.get(s+"_hand_state", ""))
        boxes.append(center(obj["bbox"]))
        zones.append(xyxy(p.get(s+"_hand_oih_box")))
        x, y, w, ht = obj["bbox"]
        annotated = p.get(s+"_hand_obj_box")
        consistent = bool(xyxy(annotated) and iou(annotated, [x, y, x+w, y+ht]) >= .5)
        refs.append((name, side ^ h, h, state, consistent))
    if len(refs) == 2 and refs[0][0] == refs[1][0]:
        flow["same_category"] += 1
        return []
    flow["usable_people"] += 1
    flow["two_objects" if len(refs) == 2 else "one_object"] += 1
    if len(refs) == 2:
        for k, fields in (("zone", zones), ("object", boxes)):
            matches[k][align(wrists, fields)] += 1
    return refs


def audit(data):
    # COCO 2017 thing ids except person. Do not accept generic pseudo objects.
    allowed = set(range(2, 91))-{12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
    things = {r["id"]: r["name"] for r in data["categories"] if r.get("isthing")}
    names = {i: v for i, v in things.items() if i in allowed and v.lower() not in
             ("person", "object", "unknown", "unlabeled", "other")}
    print("Object classes", len(names), "excluded", {k: v for k, v in things.items()
                                                      if k not in names})
    person, = [r["id"] for r in data["categories"] if r["name"] == "person"]
    ids = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    require(len(ids) == len(data["images"]) == 118287, "image count")
    count, states, present, fields = Counter(), Counter(), Counter(), Counter()
    matches = dict(zone=Counter(), object=Counter())
    rows, seen = defaultdict(list), set()
    for ann in data["annotations"]:
        photo = ann["image_id"]
        require(photo in ids and photo not in seen, "image reference")
        seen.add(photo)
        objs = ann["segments_info"]
        byid = {r["id"]: r for r in objs}
        if len(byid) != len(objs):
            count["duplicate_id_images"] += 1
            continue
        pool = []
        for p in objs:
            if p["category_id"] != person:
                continue
            present.update(p.keys())
            for s in LR:
                if s+"_hand_contact" in p:
                    fields[str(p[s+"_hand_contact"])] += 1
            r = links(p, ids[photo], byid, names, count, matches)
            pool.extend((p["id"], len(r), *item) for item in r)
        freq = Counter(q[2] for q in pool)
        for owner, n, name, a, h, state, consistent in pool:
            record = (photo, owner, name, a, h)
            states[state] += 1
            rows["contact"].append(record)
            if n == 2:
                rows["two_targets"].append(record)
            if "held" in state.lower().replace(",", "_").split("_"):
                rows["held"].append(record)
            if consistent:
                rows["object_box_agrees"].append(record)
            if freq[name] == 1:
                rows["unique_contact_name"].append(record)
    absent = [s+k for s in LR for k in ("hand_box", "hand_valid", "_hand_contact_valid")
              if not present[s+k]]
    require(len(absent) == 6 and len(seen) == len(ids) and fields["object_contact"] == 57475,
            "unexpected schema or release")
    return dict(images=len(ids), annotated=len(seen), names=len(names), observed_labels=fields,
                excluded={str(k): v for k, v in things.items() if k not in names},
                flow=count, fields=present, absent=absent, states=states, paired=matches,
                hand_box_endpoint=None, evidence_verified=False,
                support={k: cells(rows[k]) for k in ("contact", "two_targets", "held",
                                                      "object_box_agrees", "unique_contact_name")})


def run(out):
    raw = sys.stdin.buffer.read(SIZE+1)
    require(len(raw) == SIZE and sha1(b"blob %d\0" % SIZE + raw).hexdigest() == BLOB, "pinned zip")
    with ZipFile(BytesIO(raw)) as f:
        require(f.namelist() == [MEMBER] and f.getinfo(MEMBER).file_size < 1_500_000_000, "member")
        with f.open(MEMBER) as stream:
            data = json.load(stream)
    print("Schema", list(data), len(data.get("images", [])), len(data.get("annotations", [])), flush=True)
    z = audit(data)
    z.update(version=REV, blob=BLOB, sha256=sha256(raw).hexdigest())
    print(json.dumps(z))
    dump(out, z)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
