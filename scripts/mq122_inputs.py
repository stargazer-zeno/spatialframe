"""Plan MQ122 tool requests from raw pose, detection and depth observations.

python -B scripts/mq122_inputs.py MQ16 MQ8 MQ33 MQ69 MQ79 NEW
Keep rows private. Only coverage.json contains public aggregates.
"""
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import PINS
from mq105_prepare import SOURCES
from mq122_policy import dispatch, PAID
import mq122_policy

DESIGN = Path(__file__).resolve().parents[1]/"reports/mq122_lazy/protocol.md"
MAPS = "29208c4795ad402988d09d0f36df935590ce6f82d0db64e79b5cebe0c0e33f16"
PHOTOS = "dae94bd89105ca3a06e29e772cfd30465bafe57af3c8a1ac4dbf7e9fc8db4708"


def coverage(rows):
    def count(tool):
        return sum(r["use"][tool] for r in rows)
    return dict(n=len(rows), routes=dict(Counter(r["kind"] for r in rows)),
                frame_poses=len(rows), depth_views=count("depth"), crop_poses=count("crop"),
                detection_images=sum(r["use"]["detector"] > 0 for r in rows),
                detection_categories=count("detector"),
                depth_fallback=sum(bool(r["use"]["depth"]) and r["kind"] != "depth" for r in rows),
                inputs=2*sum(r["kind"] in PAID for r in rows))


def run(source, hand, lower, body, depth, out):
    public, idx, _, parts = plan(source)
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    names = {r["id"]: r["sha"] for r in checked(hand, "public.jsonl", "inputs.seal.json")}
    poses = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    seal(body/"data", PINS["body"])
    with np.load(body/"data/meta.npz", allow_pickle=False) as data:
        ids = data["ids"].tolist()
        np.testing.assert_array_equal(parts[ids], data["part"])
    seal(depth/"data", PHOTOS)
    frames = load(depth/"data/images.json")
    loc = {r["sha"]: j for j, r in enumerate(frames)}
    cap = Path((depth/"capture.path").read_text().strip())
    manifest = load(cap/"seal.json", MAPS)["files"]
    require(len(loc) == len(frames) == 91 and len(legs) == 369, "tool inventory")
    rows = []
    for i in ids:
        item, part = public[i], str(parts[i])
        sha, key = item["sha"], idx[i]["id"]
        raw = None
        if part == "hand":
            require(names[key] == sha, "hand binding")
            pts, size = poses[key]["joints"], poses[key]["size"]
        else:
            raw = legs[sha]
            require(raw["boxes"][0][:2] == [0, 0], "full frame")
            pts, size = raw["joints"][0], raw["boxes"][0][2:]
        def maps():
            j = loc[sha]
            name = f"maps/{j}.npy"
            require(frames[j]["size"] == size and digest(cap/name) == manifest[name], "depth binding")
            return np.load(cap/name, allow_pickle=False)
        def det(req):
            return raw["det"]
        def crop(j, box):
            require(list(box) == raw["boxes"][j], "crop binding")
            return raw["joints"][j]
        result = dispatch(item["question"], part, size, pts, maps, det, crop)
        rows.append(dict(i=i, sha=sha, part=part, **result))
    require(len(rows) == len(set(ids)) == len({r["sha"] for r in rows}) == 609, "training panel")
    counts = {k: coverage([r for r in rows if k in ("all", r["part"])])
              for k in ("all", "hand", "foot", "leg")}
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"coverage.json", counts)
    dump(out/"seal.json", dict(protocol=digest(DESIGN), policy=digest(Path(mq122_policy.__file__)),
         code=digest(Path(__file__)), files={k: digest(out/k) for k in ("rows.json", "coverage.json")}))
    print(counts["all"], digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=6, type=Path)
    run(*parser.parse_args().paths)
