"""Join public training-only HICO interactions and Halpe poses for mq23_hands.

Reads the pinned tar member in memory and returns local per-person records,
selected interaction records, and attrition counts. Never extracts paths.
"""
from collections import Counter, defaultdict
import json
import re
import tarfile

from mq8_data import digest
from mq23_arms import geometry, fold

PINS = {
    "halpe_train_v1.json": "c51538999e495a2725c4a55ebd74f867a77162347c035bbe0d4aa41344910d6a",
    "hico-det-instance-level.tar.gz": "ecc1f1227dac8f73bf790e19b9a14861f5f1c23ea1b176401c161efd641e5b1e",
    "hico_hoi_list.txt": "4eb37a6046daa86a04130573dd5d5b291e2c0c23ca6c07eaa1e7ddfc15aef2a6",
    "Part_State_76.txt": "9dd86bf896a1815ba8c16b6cc9cc8b0dc6714d5d88038ab2ff58c504d1e96ee8",
}
MEMBER = "hico-det-instance-level/hico-det-training-set-instance-level.json"


def training(name):
    if not re.fullmatch(r"HICO_train2015_[0-9]{8}\.jpg", name):
        raise ValueError("unexpected split")
    return name


def poses(path):
    data = json.loads(path.read_bytes())
    images = {r["id"]: r for r in data["images"]}
    assert len(images) == len(data["images"]) == len(data["annotations"]) == 41712
    assert set(images) == {r["image_id"] for r in data["annotations"]}
    result = defaultdict(list)
    for a in data["annotations"]:
        im = images[a["image_id"]]
        name = training(im["file_name"])
        w, h = im["width"], im["height"]
        x, y, dx, dy = a["bbox"]
        k = a["keypoints"]
        assert len(k) == 408 and im["source"] == "hico" and not a["iscrowd"]
        points, left, feat = geometry([k[i:i+3] for i in range(0, 39, 3)], w, h)
        result[name].append(dict(photo=name, person=a["id"], size=(w, h),
                                 box=(x, y, x+dx, y+dy), points=points,
                                 left=left, feat=feat, fold=fold(name)))
    return result


def valid(b, w, h):
    x, y, u, v = b
    return 0 <= x < u <= w and 0 <= y < v <= h


def iou(a, b):
    def area(x):
        return max(0, x[2]-x[0])*max(0, x[3]-x[1])
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter/(area(a)+area(b)-inter) if inter else 0.


def match(box, size, candidates):
    scores = sorted([(iou(box, p["box"]), i) for i, p in enumerate(candidates)
                     if p["size"] == size and valid(p["box"], *size)], reverse=True)
    if not scores:
        return "no_pose"
    best, idx = scores[0]
    if best < .5:
        return "low_iou"
    if len(scores) > 1 and best-scores[1][0] < .1-1e-12:
        return "ambiguous"
    return candidates[idx]


def hand(states):
    sides = {int(p == 6) for p, s in states if p in (6, 9) and s == 0}
    if len(sides) > 1 or any(p in (6, 9) and s == 23 for p, s in states):
        return "bilateral"
    return next(iter(sides)) if sides else "no_hold_state"


def interactions(labels, hoi, candidates, count, offset=0):
    unique = {}
    count["labels"] += len(labels)
    for r in labels:
        noun, verb = hoi[r["hoi_id"]]
        if verb != "hold" or noun == "person":
            continue
        count["named_hold"] += 1
        size = (r["width"], r["height"])
        box, obj = tuple(r["human_bbox"]), tuple(r["object_bbox"])
        if offset:
            box, obj = [(x-offset, y-offset, u, v) for x, y, u, v in (box, obj)]
        if not valid(box, *size) or not valid(obj, *size):
            count["invalid_box"] += 1
            continue
        states = tuple(sorted((a["human_part"], a["partstate"]) for a in r.get("action_labels", [])))
        unique[size, box, obj, noun, states] = hand(states)
    count["unique"] += len(unique)
    linked = []
    for key, side in unique.items():
        size, box, obj, noun, _ = key
        if isinstance(side, str):
            count[side] += 1
            continue
        count["one_listed"] += 1
        if any(key != other and iou(obj, other[2]) >= .5 for other in unique):
            count["object_conflict"] += 1
            continue
        p = match(box, size, candidates)
        if isinstance(p, str):
            count[p] += 1
            continue
        linked.append(dict(pose=p, name=noun, side=side, obj=obj, human=box, iou=iou(box, p["box"])))
    keys = Counter((t["pose"]["person"], t["name"]) for t in linked)
    for t in linked:
        p = t["pose"]
        if keys[p["person"], t["name"]] != 1:
            count["duplicate_name"] += 1
        elif p["points"] is None:
            count["no_wrists"] += 1
        else:
            count["usable"] += 1
            yield t


def join(hake, halpe, offset=0):
    for file, sha in PINS.items():
        if digest((halpe if file.startswith("halpe") else hake)/file) != sha:
            raise ValueError("input changed: "+file)
    hand_list = [s for s in (hake/"Part_State_76.txt").read_text().splitlines() if s.startswith("hand:")]
    assert hand_list[0] == "hand: hold" and hand_list[23] == "hand: hold in both hands"
    hoi = {int(k): (n, v) for k, n, v in
           (line.split() for line in (hake/"hico_hoi_list.txt").read_text().splitlines() if line.strip())}
    assert set(hoi) == set(range(1, 601))
    people = poses(halpe/"halpe_train_v1.json")
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as archive:
        data = json.load(archive.extractfile(MEMBER))
    total = Counter(pose_images=len(people), interaction_images=len(data))
    out = []
    for name, im in data.items():
        assert im["dataset"] == "hico-det" and im["path_prefix"].endswith("/train2015")
        out.extend(interactions(im["labels"], hoi, people.get(training(name), []), total, offset))
    assert total["labels"] == 117654
    return [p for sub in people.values() for p in sub], out, total
