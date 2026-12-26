"""Rebuild the pre-wrist MQ23 training cohort for mq38_run.

Keep missing positions explicit. Validate the bilateral subset against both
historical joins before deriving any new counting or classification results.
"""
from collections import Counter, defaultdict
import json
import tarfile

from mq8_data import checked
from mq16_fit import require, load
from mq23_join import interactions, training, valid, MEMBER, PINS
from mq23_transfer import verify
from mq24_data import SEALS, point
from mq31_chains import separate


def positions(k, size):
    require(len(k) == 408, "Halpe layout")
    wrists, candidates = [], []
    for side in range(2):
        wrist = point(k, 9+side, size)
        start = 94 + 21*side
        hand = [p for j in range(start, start+21) if (p := point(k, j, size)) is not None]
        center = [sum(v)/len(hand) for v in zip(*hand)] if len(hand) >= 5 else wrist
        wrists.append(wrist)
        candidates.append(center)
    return wrists, candidates


def condition(pair, size):
    require(len(pair) == 2, "left and right slots")
    if pair[0] is None:
        return "none" if pair[1] is None else "right"
    if pair[1] is None:
        return "left"
    return "both" if separate(pair, size) else "close"


def read(hake, halpe):
    for name, sha in PINS.items():
        verify(halpe if name.startswith("halpe") else hake, {name: sha})
    states = [s for s in (hake/"Part_State_76.txt").read_text().splitlines() if s.startswith("hand:")]
    require(states[0] == "hand: hold" and states[23] == "hand: hold in both hands", "hand state")
    hoi = {int(k): (n, v) for k, n, v in
           (s.split() for s in (hake/"hico_hoi_list.txt").read_text().splitlines() if s.strip())}
    require(set(hoi) == set(range(1, 601)), "HOI vocabulary")
    people = defaultdict(list)
    data = load(halpe/"halpe_train_v1.json")
    images = {r["id"]: r for r in data["images"]}
    annotations = data["annotations"]
    require(len(annotations) == len(images) == len({r["id"] for r in annotations}) == 41712
            and set(images) == {a["image_id"] for a in annotations}, "Halpe count")
    for a in annotations:
        im = images[a["image_id"]]
        photo, size = training(im["file_name"]), (im["width"], im["height"])
        require(im["source"] == "hico" and not a["iscrowd"], "pose origin")
        x, y, w, h = a["bbox"]
        k = a["keypoints"]
        # Both slots always exist, including [None, None]. This delays the MQ23
        # wrist availability filter until after ownership and duplicate checks.
        wrists, hands = positions(k, size)
        people[photo].append(dict(person=a["id"], size=size, box=(x, y, x+w, y+h),
                                  points=wrists, hands=hands, flags=[k[29], k[32]]))
    del data, annotations
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as archive:
        examples = json.load(archive.extractfile(MEMBER))
    return people, hoi, examples


def rebuild(source, original, version):
    people, hoi, examples = source
    verify(original, {"seal.json": SEALS[version]})
    old = checked(original, "links.jsonl", "seal.json")
    meta = load(original/"seal.json")
    verify(original, {"summary.json": meta["files"]["summary.json"]})
    previous = load(original/"summary.json")["flow"]
    count = Counter(pose_images=len(people), interaction_images=len(examples))
    rows, retained = [], []
    for name, im in examples.items():
        require(im["dataset"] == "hico-det" and im["path_prefix"].endswith("/train2015"), "HAKE split")
        candidates = people.get(training(name), [])
        for t in interactions(im["labels"], hoi, candidates, count, int(version == "offset")):
            p = t["pose"]
            size = p["size"]
            n = sum(q["size"] == size and valid(q["box"], *size) for q in candidates)
            require(n >= 1, "matched owner missing")
            w, c = condition(p["points"], size), condition(p["hands"], size)
            if w == "both":
                retained.append(dict(t, pose=p["person"]))
            rows.append(dict(photo=name, person=p["person"], people=n, size=size, box=p["box"],
                             obj=t["obj"], name=t["name"], side=t["side"], hands=p["hands"],
                             wrist=w, state=c, flags=p["flags"]))
    require(json.loads(json.dumps(retained)) == old, "bilateral links drifted")
    flow = dict(count, usable=len(retained), no_wrists=len(rows)-len(retained))
    require(count["usable"] == len(rows) and flow == previous, "attrition drift")
    return rows, flow
