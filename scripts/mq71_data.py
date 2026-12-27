"""Build isolated RTMW geometry for the HICO and MirrorQA training panels.

python -B scripts/mq71_data.py BASE MQ8 MQ37_RUN MQ57 MQ60 MQ61 MQ69 NEW
No target answers are unpacked. Saves features and coverage under NEW/geometry.
"""
import argparse
from pathlib import Path
import re

import numpy as np

from mq8_data import digest, dump, pair, POSE_SHA
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan
from mq39_inputs import rows
from mq64_data import archive
from mq69_data import PHOTOS, TRAIN
from mq70_predict import PINS

PROTO = Path(__file__).resolve().parents[1]/"reports/mq71_grasp/protocol.md"
POSE = ("35f148925a337d0493780892a51b055feeb5cee46f25fc88779cbee33e39a4f4",
        "136c0107b2c663c705c50f2cae5f23658b99088b1faa543c79eb2427c36b47a7")
TAGS = ("train", "held", "mirror")
SEED = 20261227


def seal(out, script, **info):
    dump(out/"seal.json", dict(protocol=digest(PROTO), code=digest(Path(script)), **info,
         files={f.name: digest(f) for f in out.iterdir() if f.is_file()}))


def check(out, script):
    info = load(out/"seal.json")
    require(info["protocol"] == digest(PROTO) and info["code"] == digest(Path(script)), "version")
    verify(out, info["files"])
    return info


def geometry(pts, size, h):
    """Screen-right minus screen-left. Non-thumb fingers must be matched by name."""
    p = np.asarray(pts, float)
    require(p.shape == (133, 3) and np.isfinite(p).all() and min(size) > 0 and h in (-1, 1),
            "pose layout")
    z = p[91:].reshape(2, 21, 3)[:, 5:].reshape(2, 4, 4, 3)
    xy = z[..., :2]
    valid = (z[..., 2] >= .5) & (xy >= 0).all(-1) & (xy < size).all(-1)
    segments = np.linalg.norm(np.diff(xy, axis=2), axis=-1)
    keep = valid.all((0, 2)) & (segments > 0).all((0, 2))
    if keep.sum() < 2:
        return np.zeros(3), int(keep.sum())
    xy = xy[:, keep]
    fold = 1-np.linalg.norm(xy[:, :, -1]-xy[:, :, 0], axis=-1)/segments[:, keep].sum(2)
    v = np.stack([fold.mean(1), z[:, keep][..., 2].mean((1, 2)),
                  -xy[..., 1].mean((1, 2))/size[1]], axis=1)
    return (v[1]-v[0])*h, int(keep.sum())


def shift(group, valid):
    rng = np.random.default_rng(SEED)
    ix = np.arange(len(group))
    for k in np.unique(group[valid]):
        ids = rng.permutation(np.flatnonzero(valid & (group == k)))
        ix[ids] = np.roll(ids, 1)
    return ix


def prepare(poses, h, scope, groups):
    require(len(poses) == len(h) == len(scope) == len(groups), "length")
    x = np.zeros((len(h), 3))
    count = np.zeros(len(h), int)
    for i in np.flatnonzero(h):
        if poses[i] is not None:
            x[i], count[i] = geometry(*poses[i], h[i])
    valid = scope & (count >= 2) & (h != 0)
    x[~valid] = 0
    perm = shift(groups, valid)
    return dict(features=x, fingers=count, valid=valid, scope=scope, perm=perm)


def run(base, teacher, prior, first, second, source, old, root):
    archive(source/"input", TRAIN)
    archive(old/"data", PINS["data"])
    output = root/"geometry"
    output.mkdir()
    with np.load(source/"input/train.npz", allow_pickle=False) as t:
        block, row, sha, h, noun = (t[k] for k in ("block", "row", "sha", "h", "noun"))
    banks = {}
    for j, folder in enumerate((first, second)):
        tag = TAGS[j]
        verify(folder, {"pose/seal.json": POSE[j], "blind/views.json": PHOTOS[j]})
        meta = load(folder/"pose/seal.json")
        require(meta["source"] == digest(folder/"blind/seal.json") and meta["weight"] == POSE_SHA,
                "pose provenance")
        pin = meta["files"]["joints.json"] if j else meta["joints"]
        verify(folder, {"pose/joints.json": pin})
        joints, views = load(folder/"pose/joints.json"), load(folder/"blind/views.json")
        poses = []
        for i in np.flatnonzero(block == j):
            p, v = joints[row[i]], views[row[i]]
            pts = p["joints"]
            require(sha[i] == p["sha"] == v["sha"] and h[i] == 1-2*int(pts[9][0] > pts[10][0]),
                    "source alignment")
            poses.append((pts, v["size"]))
        side = h[block == j]
        banks[tag] = (prepare(poses, side, np.ones(len(side), bool), noun[block == j]), side)
    with np.load(source/"input/target.npz", allow_pickle=False) as t:
        ids, side = t["ids"], t["h"]
    public = plan(base)[0]
    hands = rows(base, teacher, prior, "full")
    poses = [None]*609
    mask = np.zeros(609, bool)
    for i, (idx, im, pts, _) in enumerate(hands):
        left = pair(pts, *im["size"])[1]
        require(idx == ids[i] and public[idx]["sha"] == im["sha"]
                and side[i] == (0 if left is None else 1-2*left), "target alignment")
        poses[i] = (pts, im["size"])
        mask[i] = bool(re.search(r"\b(hold|holds|held|holding)\b", public[idx]["question"], re.I))
    with np.load(old/"data/meta.npz", allow_pickle=False) as meta:
        np.testing.assert_array_equal(ids, meta["ids"][:240])
    banks["mirror"] = (prepare(poses, np.r_[side, np.zeros(369)], mask, np.zeros(609)), side)
    audit = {}
    for tag, (g, side) in banks.items():
        for k in ("q4", "q8"):
            with np.load(old/"data"/f"{k}_{tag}.npz", allow_pickle=False) as bank:
                np.testing.assert_array_equal(bank["h"][:len(side)], side)
        v = g["valid"]
        audit[tag] = dict(n=len(v), scope=int(g["scope"].sum()),
                          paired=int((g["scope"][:len(side)] & (side != 0)).sum()),
                          matched=int(sum(g["fingers"] >= 2)), enabled=int(v.sum()),
                          singletons=int(sum(v & (g["perm"] == np.arange(len(v))))))
        print(tag, audit[tag])
        np.savez(output/(tag+".npz"), **g)
    require([a["enabled"] for a in audit.values()] == [69, 95, 103], "frozen coverage")
    dump(output/"audit.json", audit)
    seal(output, __file__, inputs=[TRAIN, PINS["data"], *POSE, *PHOTOS])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "teacher", "prior", "first", "second", "source", "old", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
