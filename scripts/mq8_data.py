"""Prepare MirrorQA training-only manifests or run an RTMW teacher without QA labels.

From project root: python scripts/mq8_data.py prepare RUN --previous OLD/attempt2/inputs.json
With the project's pose profile: python scripts/mq8_data.py pose RUN --models DIR
Writes sealed inputs, anonymous coordinates, and a SEPARATE teacher file.
"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

DATA = Path("data/annotations/native_final_review_v2")
IMAGES = Path("data/mirrorqa_dedup_v1")
POSE = "rtmw_pose/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx"
POSE_SHA = "9a9bc17c13ff0a1e37507f45a037a21bc410cd08374b0e664c57d0080843aa58"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def checked(root, file, seal):
    if digest(root/file) != json.loads((root/seal).read_bytes())["files"][file]:
        raise ValueError("Seal mismatch: "+file)
    return read(root/file)


def population(items, sources, previous):
    order = sorted((r for r in items if len(r["options"]) == 2 and
                    re.match(r"^which hand\b", r["question"].strip(), re.I)),
                   key=lambda r: sha256(("20261225:"+r["id"]).encode()).hexdigest())
    held = {t["id"] for t in previous}
    assert all(sources[t["id"]]["image_sha256"] == t["sha"] for t in previous)
    groups = {sources[k]["source_group"] for k in held}
    shas = {t["sha"] for t in previous}
    seen, rows = set(), []
    for r in order:
        s = sources[r["id"]]
        g, h = s["source_group"], s["image_sha256"]
        if g in groups or h in shas:
            continue
        assert [t[2:].strip() for t in r["options"]] == ["Left", "Right"]
        groups.add(g)
        shas.add(h)
        seen.add(r["id"])
        rows.append(dict(id=r["id"], sha=h, group=g, fold=len(rows) % 4,
                         question=r["question"], options=r["options"], name=Path(r["image"]).name))
    assert len(seen) == len(rows) and not seen & held
    return rows, len(order)


def prepare(root, prev):
    root.mkdir(parents=True, exist_ok=True)
    paths = [DATA/"train_inputs.jsonl", DATA/"sources.jsonl", prev]
    rows, n = population(read(paths[0]), {s["id"]: s for s in read(paths[1])},
                         json.loads(prev.read_bytes())["selected"])
    assert n == 360 and len(json.loads(prev.read_bytes())["selected"]) == 96
    with (IMAGES/"dedup_decisions.csv").open() as f:
        aliases = {r["image"]: r["representative"] for r in csv.DictReader(f)}
    with (root/"public.jsonl").open("x") as out:
        for r in rows:
            fn = r.pop("name")
            im = IMAGES/"images"/fn
            if not im.is_file():
                im = im.parent/aliases[fn]
            if digest(im) != r["sha"]:
                raise ValueError("image mismatch")
            print(json.dumps(dict(r, image=str(im)), ensure_ascii=False), file=out)
    seal = dict(total=n, previous=96, n=len(rows), upstream=[digest(p) for p in paths],
                source=digest(Path(__file__)), files={"public.jsonl":digest(root/"public.jsonl")})
    dump(root/"inputs.seal.json", seal)
    print(seal)


def candidate(pts, hand, w, h):
    # Independent of the question. Dense hand landmarks when reliable, otherwise wrist.
    joint = 9+hand
    start = 91+hand*21
    def ok(k):
        x,y,s = pts[k]
        return s >= .5 and 0 <= x < w and 0 <= y < h
    ids = [j for j in range(start,start+21) if ok(j)]
    if len(ids) < 5:
        ids = [joint] if ok(joint) else []
    if not ids:
        return None
    return [sum(float(pts[j][a]) for j in ids)/len(ids) for a in (0,1)]


def pair(pts, w, h):
    hands = [candidate(pts, i, w, h) for i in (0,1)]
    if any(p is None for p in hands):
        return [], None
    if math.dist(*hands) < max(8, .035*min(w,h)) or hands[0][0] == hands[1][0]:
        return [], None
    return sorted(hands), int(hands[0][0] > hands[1][0])


def pose(root, models):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from rtmlib import RTMPose
    from unittest.mock import patch
    from PIL import Image
    rows=checked(root,"public.jsonl","inputs.seal.json")
    assert digest(models/POSE)==POSE_SHA
    cv2.setNumThreads(1)
    session = ort.InferenceSession
    def limited(*args, **kwargs):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        kwargs["sess_options"] = opts
        return session(*args, **kwargs)
    with patch.object(ort,"InferenceSession", limited):
        teacher=RTMPose(str(models/POSE), model_input_size=(192,256), to_openpose=False,
                        backend="onnxruntime", device="cpu")
    available=0
    files=["regions.jsonl","teacher.jsonl"]
    with (root/files[0]).open("x") as public, (root/files[1]).open("x") as private:
        for i,r in enumerate(rows):
            im=Image.open(r["image"]).convert("RGB")
            w,h=im.size
            xy,s=teacher(np.asarray(im)[:,:,::-1].copy(), bboxes=[[0,0,w,h]])
            pts=np.column_stack((xy[0],s[0])).tolist()
            assert len(pts)==133 and np.isfinite(pts).all()
            points,left=pair(pts,w,h)
            available+=bool(points)
            print(json.dumps(dict(id=r["id"],points=points)),file=public)
            print(json.dumps(dict(id=r["id"], left_index=left, size=[w,h],
                                  joints=pts, evidence_verified=False)),file=private)
            if (i+1)%50==0:
                print("pose",i+1,flush=True)
    seal=dict(count=len(rows),available=available,weight=POSE_SHA,ort=ort.__version__,
              code=digest(Path(__file__)),inputs=digest(root/"inputs.seal.json"),
              files={f:digest(root/f) for f in files})
    dump(root/"pose.seal.json",seal)
    print(seal)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","pose"])
    p.add_argument("run",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--models",type=Path)
    args=p.parse_args()
    if args.mode=="prepare":
        prepare(args.run,args.previous)
    else:
        pose(args.run,args.models)
