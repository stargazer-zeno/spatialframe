"""Recover held-participant VISOR training features for the MQ75 diagnostic.

python -B scripts/mq75_data.py MQ22_TRAIN TREE RAW REUSE NEW_DIR
Inputs are sparse training polygons. Outputs are private arrays and a receipt.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump

SEED = 20261227
SOURCE = "fff9ef1b6b17329fb9ad0489536916ee6be423be3b782515d654a9c16ab33f5e"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def split(ids):
    people, group = np.unique(ids, return_inverse=True)
    rank = np.random.default_rng(SEED).permutation(len(people)).argsort()
    return group, (rank % 4)[group]


def guard(table, key, fold):
    require(table.setdefault(key, fold) == fold, "cross-fold collision")


def label(hands, target):
    matches = [j for j, h in enumerate(hands) if h["in_contact_object"] == target["id"]]
    require(len(matches) == 1, "ambiguous contact")
    return 2 * matches[0] - 1


def raster(e):
    import cv2
    mask = np.zeros((270, 480), dtype=np.uint8)
    for poly in e["segments"]:
        if len(poly) >= 3:
            cv2.fillPoly(mask, [np.rint(np.asarray(poly) / 4).astype(np.int32)], 1)
    return mask


def features(distance, values):
    global_ = [-distance / 1920, -math.log1p(distance / 100)]
    if not values.size:
        return global_ + [0.] * 4
    return global_ + [math.exp(-float(values.min()) / 3), float(np.mean(values <= 3)),
                      math.sqrt(np.mean(values <= 10)), math.exp(-float(values.mean()) / 30)]


def signature(mask):
    return sha256(np.packbits(mask)).digest()


def extract(source, tree, raw, reuse, out):
    import cv2
    from mq8_contacts import box
    from mq8_visor import center
    from mq12_visor import select
    from mq22_contact import verify
    from mq22_source import check, entries
    cv2.setNumThreads(1)
    require(digest(source / "seal.json") == SOURCE, "training extraction")
    rows, _ = verify(source)
    subset = [r for r in rows if r.get("targets")]
    n = len(subset)
    lookup = {(r["video"], r["image"]): i for i, r in enumerate(subset)}
    require(len(lookup) == n == 11431, "frame inventory")
    group, fold = split([r["person"] for r in subset])
    x = np.zeros((n, 2, 2, 6))
    y = np.zeros((n, 2))
    videos, clips, masks = {}, {}, {}
    empty = 0
    out.mkdir()
    for number, (path, meta) in enumerate(entries(tree, raw, reuse).values(), 1):
        data = path.read_bytes()
        check(data, meta)
        for f in json.loads(data)["video_annotations"]:
            info = f["image"]
            i = lookup.pop((info["video"], info["name"]), None)
            if i is None:
                continue
            r = subset[i]
            require(info["video"] == path.stem and info["subsequence"] == r["clip"], "frame")
            guard(videos, path.stem, fold[i])
            guard(clips, (path.stem, r["clip"]), fold[i])
            _, hands, targets, _ = select(f)
            hands.sort(key=lambda h: center(box(h)))
            objects = sorted((o for _, o in targets), key=lambda o: o["name"].strip().casefold())
            require([center(box(h)) for h in hands] == r["hands"] and
                    len(objects) == len(r["targets"]) and r["order"] in (0, 1), "alignment")
            pair = [raster(h).astype(bool) for h in hands]
            key = tuple(sorted(signature(m) for m in pair))
            empty += sum(not m.any() for m in pair)
            for t, obj in enumerate(objects):
                y[i, t] = label(hands, obj)
                ref = r["targets"][t]
                point = center(box(obj))
                require(ref["name"] == obj["name"].strip().casefold() and ref["point"] == point
                        and y[i, t] == 2 * (ref["side"] ^ r["order"]) - 1, "link check")
                mask = raster(obj)
                guard(masks, (key, signature(mask)), fold[i])
                distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
                for j, inside in enumerate(pair):
                    x[i, t, j] = features(math.dist(point, r["hands"][j]), distance[inside])
        if number % 20 == 0:
            print(number, "files checked,", len(lookup), "frames left", flush=True)
    validate(x, y, group, fold)
    require(not lookup, "unmatched frames")
    np.savez(out / "train.npz", x=x, y=y, group=group, fold=fold)
    receipt = dict(source=SOURCE, code=digest(Path(__file__)), video_count=len(videos),
                   clip_count=len(clips), signatures=len(masks), empty_hand_masks=empty,
                   python_numpy=np.__version__, cv2=cv2.__version__, seed=SEED,
                   train=digest(out / "train.npz"))
    dump(out / "seal.json", receipt)
    print(receipt)


def validate(x, y, group, fold):
    require(x.shape == (11431, 2, 2, 6) and y.shape == x.shape[:2] and
            np.isfinite(x).all() and not x[y == 0].any(), "features or padding")
    dual = y[:, 1] != 0
    require((abs(y[:, 0]) == 1).all() and dual.sum() == 7585 and
            (y[dual, 0] == -y[dual, 1]).all(), "target population")
    require(group.shape == (len(x),) and np.array_equal(np.unique(group), np.arange(28))
            and np.array_equal(fold, split(group)[1]), "fold mismatch")


def read(source):
    seal = json.loads((source / "seal.json").read_bytes())
    require(seal["train"] == digest(source / "train.npz") and seal["source"] == SOURCE
            and seal["code"] == digest(Path(__file__)), "input seal")
    with np.load(source / "train.npz", allow_pickle=False) as arrays:
        data = tuple(arrays[k] for k in ("x", "y", "group", "fold"))
    validate(*data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "tree", "raw", "reuse", "out"):
        parser.add_argument(arg, type=Path)
    extract(**vars(parser.parse_args()))
