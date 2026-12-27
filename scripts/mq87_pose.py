"""Measure RTMW on MQ87's image-only inputs and seal the original MQ60 routes.

python -B scripts/mq87_pose.py PANEL MODELS NEW
Partial or untrusted anatomy is not a replacement for a contact annotation.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time
from mq8_data import digest, dump, POSE, POSE_SHA
from mq77_inputs import load
from mq77_policy import require
from mq57_prepare import photo
from mq58_pose import FIELDS
from mq60_pose import route, fingerprint
from mq87_select import PLAN, PROTOCOL


def views(root):
    manifest = load(root/"seal.json")
    require(manifest["plan"] == PLAN == digest(PROTOCOL), "protocol")
    rows = load(root/"views.json", manifest["files"]["views.json"])
    require(len(rows) == len({r["sha"] for r in rows}) == 68
            and all(set(r) == set(FIELDS) for r in rows), "input whitelist")
    return rows


def pose(root, models, out):
    import numpy as np
    import cv2
    import onnxruntime as ort
    from rtmlib import RTMPose
    from unittest.mock import patch
    require(digest(models/POSE) == POSE_SHA, "pose model")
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
    out.mkdir()
    results, routes, jobs = [], [], []
    started = time.monotonic()
    for i, r in enumerate(views(root)):
        xy, s = model(np.asarray(photo(r))[:, :, ::-1].copy(), bboxes=[r["person"]])
        joints = np.column_stack((xy[0], s[0]))
        require(joints.shape == (133, 3) and np.isfinite(joints).all(), "pose")
        routes.append(route(r, i, joints[9:11].tolist(), jobs))
        results.append(dict(i=i, sha=r["sha"], joints=joints.tolist(), evidence_verified=False))
    summary = dict(seconds=time.monotonic()-started, count=Counter(str(v["count"]) for v in routes),
                   action=Counter(str(v["count"]) for v in routes if v["action"]),
                   jobs=len(jobs), fingerprint=fingerprint(jobs))
    for k, x in (("joints", results), ("jobs", jobs), ("map", routes), ("coverage", summary)):
        dump(out/(k+".json"), x)
    dump(out/"seal.json", dict(source=digest(root/"seal.json"), weight=POSE_SHA,
        code=digest(Path(__file__)), protocol=digest(PROTOCOL), python=sys.version,
        ort=ort.__version__, numpy=np.__version__,
        files={k: digest(out/k) for k in ("joints.json", "jobs.json", "map.json", "coverage.json")}))
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "models", "out"):
        cli.add_argument(key, type=Path)
    pose(**vars(cli.parse_args()))
