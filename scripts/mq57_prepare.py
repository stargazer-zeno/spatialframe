"""Create blind MQ57 inputs or infer wrist positions on CPU using RTMW.

python -B scripts/mq57_prepare.py prepare PANEL IMAGE_DIR NEW
python -B scripts/mq57_prepare.py pose BLIND MODELS NEW
No answers or left/right ordering labels are exported to visual inputs.
"""
import argparse
from pathlib import Path
from hashlib import sha256
import sys
from mq8_data import digest, dump, POSE, POSE_SHA
from mq16_fit import load, require
from mq57_fetch import read_panel

PANEL = "bbe42236027d746b3da9bac18d56aff5e619ccc42b1cfd14d53cdc05f1ddc3ec"


def photo(r):
    from PIL import Image
    p = Path(r["image"])
    require(digest(p) == r["sha"], "image changed")
    with Image.open(p) as im:
        require(im.format == "JPEG" and list(im.size) == r["size"], "image size")
        return im.convert("RGB")


def prepare(panel, root, out):
    require(digest(panel/"rows.json") == PANEL, "panel")
    seen, rows = set(), []
    for r in read_panel(panel):
        keep = {k: r[k] for k in ("name", "sha", "size", "person", "points", "obj")}
        keep["image"] = str(root/Path(r["path"]).name)
        image = photo(keep)
        key = (image.size, sha256(image.tobytes()).hexdigest())
        require(key not in seen and keep["points"][0][0] < keep["points"][1][0], "image or order")
        seen.add(key)
        rows.append(keep)
    out.mkdir()
    dump(out/"views.json", rows)
    dump(out/"seal.json", dict(panel=PANEL, code=digest(Path(__file__)), views=digest(out/"views.json")))
    print("unique images", len(rows), "views", digest(out/"views.json"))


def views(root):
    require(load(root/"seal.json") == dict(panel=PANEL, code=digest(Path(__file__)),
                                          views=digest(root/"views.json")), "blind inputs")
    data = load(root/"views.json")
    require(len(data) == 112, "incomplete")
    return data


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
    results = []
    for i, r in enumerate(views(root)):
        xy, s = model(np.asarray(photo(r))[:, :, ::-1].copy(), bboxes=[r["person"]])
        joints = np.column_stack((xy[0], s[0]))
        require(joints.shape == (133, 3) and np.isfinite(joints).all(), "pose")
        results.append(dict(i=i, sha=r["sha"], joints=joints.tolist(), evidence_verified=False))
    dump(out/"joints.json", results)
    dump(out/"seal.json", dict(source=digest(root/"seal.json"), weight=POSE_SHA,
                               joints=digest(out/"joints.json"), code=digest(Path(__file__)),
                               python=sys.version, ort=ort.__version__, numpy=np.__version__))
    print("poses", len(results), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "pose"))
    for k in ("root", "assets", "out"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    (prepare if args.mode == "prepare" else pose)(args.root, args.assets, args.out)
