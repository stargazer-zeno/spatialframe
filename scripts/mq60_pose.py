"""Build direct and anonymous action requests from frozen images and RTMW."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from mq8_data import digest, dump, POSE, POSE_SHA
from mq16_fit import load, require
from mq57_prepare import photo
from mq58_pose import inside, reliable, pair, FIELDS
import mq60_fetch
from mq60_panel import PROTOCOL


def views(root):
    seal = load(root/"seal.json")
    require(seal == dict(panel=mq60_fetch.ROWS, views=digest(root/"views.json"),
                         distinct=354, code=digest(Path(mq60_fetch.__file__))), "blind seal")
    data = load(root/"views.json")
    require(len(data) == 242 and all(set(r) == set(FIELDS) for r in data), "blind fields")
    return data


def fingerprint(rows):
    rel = [dict(r, image=Path(r["image"]).name) for r in rows]
    return sha256(json.dumps(rel, sort_keys=True, allow_nan=False).encode()).hexdigest()


def route(r, i, wrists, jobs):
    size = r["size"]
    valid = [j for j, p in enumerate(wrists) if reliable(p, size)]
    n = len(valid)
    best = None
    if n == 1:
        best = valid[0]
    if n == 2 and wrists[0][2] != wrists[1][2]:
        best = int(wrists[0][2] < wrists[1][2])
    direct = len(jobs)
    jobs.append(dict(r, i=i, points=[]))
    ref = None
    if n and all(inside(p, size) for p in wrists):
        z = pair(wrists)
        if z:
            ref = [len(jobs), z["left"]]
            jobs.append(dict(r, i=i, points=z["points"]))
    return dict(direct=direct, action=ref, count=n, best=best)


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
    for i, r in enumerate(views(root)):
        xy, s = model(np.asarray(photo(r))[:, :, ::-1].copy(), bboxes=[r["person"]])
        joints = np.column_stack((xy[0], s[0]))
        require(joints.shape == (133, 3) and np.isfinite(joints).all(), "pose")
        routes.append(route(r, i, joints[9:11].tolist(), jobs))
        results.append(dict(i=i, sha=r["sha"], joints=joints.tolist(), evidence_verified=False))
    summary = dict(count=Counter(str(v["count"]) for v in routes),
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
