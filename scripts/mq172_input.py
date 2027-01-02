"""Build MQ172 train-only torso arrays, preserving the sealed MQ81 identities.

python -B scripts/mq172_input.py RAW MQ81_DATA NEW_DIR
Reads the official train allowlist and calibration. Writes a private NPZ and seal.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from mq81_data import camera, digest, dump, paths, read_members, require, split
from mq81_views import SEAL, load_data

PLAN = Path(__file__).resolve().parents[1]/"reports/mq172_axis/protocol.md"
PIN = "248c7d45b768f21822a0f7e6e22158064c7f04816813f277596d99eb1a22e08c"
LABELS = ("left_ankle","right_ankle","pelvis","neck","left_hip","right_hip",
          "left_shoulder","right_shoulder")
same = np.testing.assert_array_equal


def ingest(raw, folder, out):
    import ezc3d
    require(digest(PLAN) == PIN and ezc3d.__version__ == "1.5.19", "protocol or reader")
    data = load_data(folder)
    meta = json.loads((folder/"members.json").read_bytes())
    people, clips = split(raw)
    cameras, joints = paths(people, clips)
    require(len(joints) == 390 and set(joints) == set(meta), "training set")
    for name, buf in read_members(raw,"trainval-cameras",cameras):
        k,e = camera(buf)
        same(k,data["K"][cameras[name]])
        same(e,data["E"][cameras[name]])
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"train.c3d"
        for name, buf in read_members(raw,"trainval-joints_3d",joints):
            i = joints[name]
            record = meta[name]
            require(record["index"] == i and hashlib.sha256(buf).hexdigest() == record["sha256"],
                    "clip identity")
            path.write_bytes(buf)
            c = ezc3d.c3d(str(path))
            p = c["parameters"]["POINT"]
            labels = p["LABELS"]["value"]
            require(p["RATE"]["value"][0] == 50 and p["UNITS"]["value"] == ["mm"] and
                    p["SKEL"]["value"] == ["aspset_17j"] and labels == record["labels"]
                    and len(set(labels)) == len(labels) == 17, "format")
            ix = [labels.index(v) for v in LABELS]
            x = c["data"]["points"][:3].transpose(2,1,0)[:,ix]
            r = c["data"]["meta_points"]["residuals"][0].T[:,ix]
            ok = (r >= 0) & np.isfinite(r) & np.isfinite(x).all(-1)
            require(x.shape == (record["frames"],8,3), "clip dimensions")
            rows[i] = x,ok
    x,ok = (np.concatenate([rows[j][k] for j in range(390)]) for k in (0,1))
    lengths = [len(rows[j][0]) for j in range(390)]
    same(data["subject"],np.repeat([people.index(s) for s,_ in clips],lengths))
    same(data["clip"],np.repeat(np.arange(390),lengths))
    same(data["frame"],np.concatenate([np.arange(n) for n in lengths]))
    same(data["x"][:,:2],x[:,:2])
    same(data["ok"][:,:2],ok[:,:2])
    require(len(x) == 81097, "frame count")
    out.mkdir()
    np.savez(out/"data.npz", **dict(data,x=x,ok=ok))
    dump(out/"seal.json", dict(plan=PIN,source=SEAL,code=digest(Path(__file__)),labels=LABELS,
         archive=digest(out/"data.npz"),frames=len(x),invalid=(~ok).sum(0).tolist()))
    print(len(rows), len(x), (~ok).sum(0), digest(out/"seal.json"))


def loaded(folder, pin):
    require(digest(folder/"seal.json") == pin and digest(PLAN) == PIN, "input or plan changed")
    meta = json.loads((folder/"seal.json").read_text())
    require(meta["source"] == SEAL and meta["plan"] == PIN and meta["labels"] == list(LABELS)
            and meta["code"] == digest(Path(__file__)) and meta["archive"] == digest(folder/"data.npz"),
            "unsealed inputs")
    with np.load(folder/"data.npz", allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    ingest(**vars(p.parse_args()))
