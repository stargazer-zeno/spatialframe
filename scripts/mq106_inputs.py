"""Build locked MQ106 train-only SAM prompts and separate geometry joins.

python -B scripts/mq106_inputs.py hico MQ90 MQ57 MQ60 MQ87 OUT
python -B scripts/mq106_inputs.py visor MQ88 MQ105 TREE VJSON PROBE INVENTORY RGB OUT
Only the three fields of each prompt are exposed to the segmentation runner.
"""
import argparse
import json
import hashlib
from pathlib import Path
import re

import numpy as np

from mq8_contacts import box
from mq8_data import digest, dump
from mq8_visor import center
from mq22_source import entries, check
from mq77_inputs import load, seal
from mq77_policy import require

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq106_masks/protocol.md"
REGISTRY = "5eb47fb356fef28d75e127d8e09663d5e75eaddfae25e6ddb302431b461696b0"
PAIR = "f817964166ab29275451c9092ad33b5c811febd09c37f92937f525e47c8ec4c9"
INVENTORY = "020efec570156be213b75b8a55c436c72d389e02992895127e3067e4cdb2259c"
DINO = "84eb42c9dbd495fc766e767229f4026ed554016deb2666418946c78660fef35e"
IMAGES = "86155e0da0a445e231fd24f6f2e70645db7fd130ccf26c01ea173be110ccb2da"
POSE = ("f8131ed997aa1c14c4f605ac1acab7dad01a079cf288800a318904af4f796a1a",
        "fc70647f4720c296bebaa1fd4681cad207f1af52a13a80806f4a51da996a1dba",
        "ac427aa6b5613eb0f1ed690f3eb9175ef2263d5c2c4e85876f2a547948ffbe03")
SEED = 20261227


def stamp():
    return dict(plan=digest(PROTOCOL), builder=digest(Path(__file__)))


def save(out, kind, table, coverage):
    table.sort(key=lambda item: item[0]["sha"])
    require(len(table) == len({v["sha"] for v, _ in table}) > 0, "duplicate inputs")
    out.mkdir()
    for name, col in (("prompts", 0), ("join", 1)):
        dump(out/(name+".json"), [s[col] for s in table])
    dump(out/"seal.json", dict(kind=kind, coverage=coverage, **stamp(),
         files={name: digest(out/name) for name in ("prompts.json", "join.json")}))
    print(kind, len(table), coverage, digest(out/"seal.json"))


def fingers(pts, size):
    z = np.asarray(pts, float)
    require(z.shape == (133, 3) and np.isfinite(z).all(), "skeleton")
    joints = z[91:].reshape(2, 21, 3)[:, 5:].reshape(2, 4, 4, 3)
    ok = ((joints[..., 2] >= .5) & (joints[..., :2] >= 0).all(-1)
          & (joints[..., :2] < size).all(-1)).all(axis=(0, 2))
    return joints[:, ok, -1, :2].tolist() if ok.sum() >= 2 else None


def hico(prev, first, second, third, out):
    from mq90_rules import vote
    seal(prev/"replay", DINO)
    detections = load(prev/"replay/decisions.json")
    images = load(prev/"requests.json", IMAGES)
    joints = [j for folder, pin in zip((first, second, third), POSE)
              for j in load(folder/"pose/joints.json", pin)]
    table = []
    require(len(images) == len({p["sha"] for p in images}) == 422, "training inventory")
    for i, (r, z, pose) in enumerate(zip(images, detections, joints, strict=True)):
        require(r["sha"] == z["sha"] == pose["sha"] and
                re.fullmatch(r"HICO_train2015_[0-9]+\.jpg", r["file"]), "HICO photo")
        if z["state"] != 3 or z["top"] is None:
            continue
        require(z["top"] == 0, "non-leading detector choice")
        wrists = [p[:2] for p in pose["joints"][9:11]]
        rect = z["boxes"][0]
        require(vote(wrists, rect) == z["S"] != 0, "changed wrist or detector box")
        table.append((dict(sha=r["sha"], file=r["file"], box=rect),
                      dict(i=i, wrists=wrists, tips=fingers(pose["joints"], r["size"]),
                           size=r["size"], original=z["S"])))
    require(len(table) == 244, "HICO coverage")
    save(out, "hico", table, dict(photos=422, pair=sum(z["state"] == 3 for z in detections),
                                 usable=len(table), tips=sum(t["tips"] is not None for _, t in table)))


def path_of(r):
    relative = "/".join((r["person"], r["video"], r["image"]))
    require(re.fullmatch(r"P\d\d/P\d\d_\d{2,3}/P\d\d_\d{2,3}_frame_\d+\.jpg", relative), "train path")
    return relative


def admitted(path, expected):
    if not path.is_file():
        return None
    require(not path.is_symlink(), "symlink")
    data = path.read_bytes()
    check(data, expected)
    return hashlib.sha256(data).hexdigest()


def boxes(frame, r, j):
    """Match the stored query to an object and hand rectangles without contact IDs."""
    items = [(a["name"].strip().casefold(), box(a)) for a in frame["annotations"]]
    target = r["targets"][j]
    obj, = [b for name, b in items if b and name == target["name"] and center(b) == target["point"]]
    hands = []
    for p in r["hands"]:
        b, = [b for name, b in items if b and name in ("left hand", "right hand") and center(b) == p]
        hands.append(b)
    return hands, obj


def visor(previous, pairing, tree, annotations, probe, inventory, cache, out):
    rows = load(previous/"data/rows.json", REGISTRY)
    pairs = load(pairing/"contact/pairs.json", PAIR)
    available = load(inventory, INVENTORY)
    index = {}
    for group in pairs:
        for i, j in group:
            r = rows[i]
            key = path_of(r)
            require(key not in index, "duplicate frame")
            index[key] = (i, j)
    require(len(index) == 794, "contact panel")
    old = probe/"rgb_frames/train"
    usable = {}
    for a in pairs:
        files = [path_of(rows[i]) for i, j in a]
        if not all(k in available for k in files):
            continue
        found = {}
        for k in files:
            use_old = (old/k).is_file()
            sha = admitted((old if use_old else cache)/k, available[k])
            if sha:
                found[k] = (sha, use_old)
        if len(found) == 2:
            usable.update(found)
    wanted = {(rows[index[k][0]]["video"], rows[index[k][0]]["image"]): k for k in usable}
    table = []
    for path, meta in entries(tree, annotations, probe).values():
        if path.stem not in {v for v, _ in wanted}:
            continue
        blob = path.read_bytes()
        check(blob, meta)
        for frame in json.loads(blob)["video_annotations"]:
            im = frame["image"]
            k = wanted.pop((path.stem, im["name"]), None)
            if k is None:
                continue
            i, j = index[k]
            r = rows[i]
            require(im["video"] == r["video"] and im["subsequence"] == r["clip"], "clip")
            hands, obj = boxes(frame, r, j)
            table.append((dict(sha=usable[k][0], file=k, box=obj),
                          dict(i=i, j=j, hands=hands, size=[1920, 1080])))
    require(not wanted and len(table) == len(usable), "annotation coverage")
    save(out, "visor", table, dict(pairs=len(pairs), present=len(usable)//2,
          old_frames=sum(old_flag for _, old_flag in usable.values()),
          old_pairs=sum(any(usable.get(path_of(rows[i]), (None, False))[1] for i, j in a) for a in pairs)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=("hico", "visor"))
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    (hico if args.panel == "hico" else visor)(*args.paths)
