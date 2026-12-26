"""Isolate MQ57 image inputs, run one reflected pose pass, freeze anonymous views.

python -B scripts/mq58_pose.py MQ57 MODELS NEW
Use the pose environment. Anatomy and scores stay outside the request file.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from mq8_data import POSE, POSE_SHA, dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq57_prepare import photo

METHODS = ("R", "F", "U", "C")
FIELDS = ("image", "name", "person", "size", "sha")
ORIGINAL = "35f148925a337d0493780892a51b055feeb5cee46f25fc88779cbee33e39a4f4"
BLIND = "3128a6896471d18625422324e699d15568db6ba5637d20dcb2dea58fe6df3507"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq58_cross/protocol.md"


def project(old):
    verify(old, {"pose/seal.json": ORIGINAL, "blind/seal.json": BLIND})
    seal = load(old/"pose/seal.json")
    require(seal["weight"] == POSE_SHA and seal["source"] == BLIND, "pose source")
    verify(old, {"pose/joints.json": seal["joints"], "blind/views.json": load(old/"blind/seal.json")["views"]})
    rows = [{k: r[k] for k in FIELDS} for r in load(old/"blind/views.json")]
    poses = load(old/"pose/joints.json")
    require(len(rows) == len(poses) == 112 and all(r["sha"] == p["sha"] and i == p["i"]
            and not p["evidence_verified"] for i, (r, p) in enumerate(zip(rows, poses))), "source order")
    return rows, [p["joints"][9:11] for p in poses]


def reflect(wrists, width):
    return [[width-1-x, y, score] for x, y, score in reversed(wrists)]


def inside(wrist, size):
    x, y, _ = wrist
    return 0 <= x < size[0] and 0 <= y < size[1]


def reliable(wrist, size):
    return inside(wrist, size) and wrist[2] >= .5


def pair(wrists):
    a, b = [list(v[:2]) for v in wrists]
    if a[0] == b[0]:
        return None
    return dict(points=sorted((a, b)), left=int(a[0] > b[0]))


def consistent(a, b):
    d = lambda p, q: math.dist(p[:2], q[:2])
    same = max(d(a[0], b[0]), d(a[1], b[1]))
    return same < min(d(a[0], b[1]), d(a[1], b[0])) and 2*same < min(d(*a), d(*b))


def branches(a, b, size):
    require(np.asarray([a, b]).shape == (2, 2, 3) and np.isfinite([a, b]).all(), "wrist tensors")
    mean = np.mean([a, b], axis=0).tolist()
    flags = [reliable(p, size) for p in a]
    base = pair(a) if all(flags) else None
    avg = pair(mean) if all(reliable(p, size) for p in mean) else None
    out = dict(R=base, F=avg, U=base, C=base)
    status = "original_pair" if base else "not_single"
    if sum(flags) == 1:
        if not all(inside(p, size) for p in [*a, *b]):
            return out, "outside"
        k = flags.index(True)
        trial = pair([a[i] if i == k else mean[i] for i in range(2)])
        out["U"] = trial
        if not trial:
            status = "tied"
        elif not reliable(b[k], size):
            status = "anchor"
        elif not consistent(a, b):
            status = "geometry"
        else:
            out["C"], status = trial, "recovered"
    return out, status


def build(rows, original, mirrored):
    jobs, private = [], []
    counts = Counter()
    for i, (r, a, reflected) in enumerate(zip(rows, original, mirrored, strict=True)):
        m = reflect(reflected, r["size"][0])
        groups, reason = branches(a, m, r["size"])
        counts[reason] += 1
        table, refs = [], {}
        for name, spec in groups.items():
            refs[name] = None
            if spec is not None:
                pts = spec["points"]
                if pts not in table:
                    table.append(pts)
                    jobs.append(dict(r, i=i, points=pts))
                refs[name] = [len(jobs)-len(table)+table.index(pts), spec["left"]]
        private.append(dict(i=i, refs=refs, status=reason))
    sizes = {k: sum(x["refs"][k] is not None for x in private) for k in METHODS}
    return jobs, private, dict(coverage=sizes, reasons=counts, jobs=len(jobs), photos=len(rows))


def run(old, models, out):
    import cv2
    import onnxruntime as ort
    from rtmlib import RTMPose
    rows, original = project(old)
    require(digest(models/POSE) == POSE_SHA and ort.__version__ == load(old/"pose/seal.json")["ort"],
            "pose model or runtime")
    out.mkdir()
    dump(out/"inputs.json", rows)
    cv2.setNumThreads(1)
    session = ort.InferenceSession
    def limited(*args, **kwargs):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        kwargs["sess_options"] = opts
        return session(*args, **kwargs)
    with patch.object(ort, "InferenceSession", limited):
        model = RTMPose(str(models/POSE), model_input_size=(192, 256), to_openpose=False,
                        backend="onnxruntime", device="cpu")
    mirrors, seconds = [], 0.
    for r in rows:
        im = np.asarray(photo(r))[:, ::-1, ::-1].copy()
        w = r["size"][0]
        x, y, u, v = r["person"]
        start = time.monotonic()
        xy, s = model(im, bboxes=[[w-u, y, w-x, v]])
        seconds += time.monotonic()-start
        pts = np.column_stack((xy[0], s[0]))
        require(pts.shape == (133, 3) and np.isfinite(pts).all(), "joint tensor")
        mirrors.append(pts.tolist())
    jobs, private, summary = build(rows, original, [v[9:11] for v in mirrors])
    dump(out/"flipped.json", mirrors)
    dump(out/"jobs.json", jobs)
    dump(out/"map.json", private)
    dump(out/"coverage.json", summary)
    dump(out/"seal.json", dict(weight=POSE_SHA, original=ORIGINAL, source=BLIND, seconds=seconds,
          ort=ort.__version__, code=digest(Path(__file__)), protocol=digest(PROTOCOL),
          files={k: digest(out/k) for k in ("inputs.json", "flipped.json", "jobs.json",
                                           "map.json", "coverage.json")}))
    print(summary, "seconds", seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "models", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
