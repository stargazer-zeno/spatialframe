"""Read only ASPset-510 v1 train clips and cameras into a local geometry archive.

python -B scripts/mq81_data.py RAW NEW
RAW contains the three original tarballs. Requires NumPy and ezc3d 1.5.19.
Does not extract any archive path or read image or video inputs.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

PLAN = "4849dc305d4be06d25af3f95fc7a555bd002cb30d9973414dab72fbc6ea0aea7"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq81_views/protocol.md"
PINS = dict(zip(("common-splits", "trainval-cameras", "trainval-joints_3d"), (
    "80cc3a7210d45e3bcd15384768c9af05664963144f10c5d4b89cac02b5f12330",
    "f0fd95d2c95afee01a8f259de415e2dd223e9d0249f4dcf362fb7e47a00ecb81",
    "19d6a18380d80e4c9d80ff85be7becb2830e8a6cc8d61685606e6057912bf403")))
VIEWS = ("left", "mid", "right")
JOINTS = ("left_ankle", "right_ankle", "left_knee", "right_knee")
BASE = "ASPset-510/trainval/"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def read_members(root, name, allow):
    """Reject duplicates and missing files. Skip unrequested members before extraction."""
    path = root/f"aspset510_v1_{name}.tar.gz"
    require(digest(path) == PINS[name], "unrecognized package " + name)
    pending = set(allow)
    require(len(pending) == len(allow) > 0, "allowlist")
    with tarfile.open(path, "r:gz") as fp:
        for info in fp:
            if info.name not in allow:
                continue
            require(info.name in pending and info.isfile() and 0 < info.size <= 2**22, "member")
            pending.remove(info.name)
            yield info.name, fp.extractfile(info).read()
    require(not pending, "missing files")


def training(text):
    rows = []
    held = set()
    for s, c, part, cam in csv.reader(io.StringIO(text)):
        if part != "train":
            held.add(s)
            continue
        require(s.isalnum() and c.isalnum() and cam == "all", "unexpected train entry")
        rows.append((s, c))
    require(not (held & {s for s,c in rows}), "train subject overlap")
    require(len(rows) == len(set(rows)), "duplicate clip")
    return sorted(rows)


def split(root):
    name = "ASPset-510/splits.csv"
    txt = dict(read_members(root, "common-splits", {name}))[name].decode()
    rows = training(txt)
    counts = Counter(a for a,b in rows)
    require(len(counts) == 13 and set(counts.values()) == {30}, "scope")
    return sorted(counts), rows


def camera(buf):
    cfg = json.loads(buf)
    k = np.asarray(cfg["intrinsic_matrix"], float).reshape(3,4)
    e = np.asarray(cfg["extrinsic_matrix"], float).reshape(4,4)
    require(np.isfinite(k).all() and np.isfinite(e).all() and k[0,0] > 0 and k[1,1] > 0,
            "camera values")
    np.testing.assert_allclose(k[:,3], 0)
    np.testing.assert_allclose(k[2], [0,0,1,0])
    np.testing.assert_allclose(e[3], [0,0,0,1])
    r = e[:3,:3]
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-5)
    require(abs(np.linalg.det(r)-1) < 1e-5, "camera handedness")
    return k[:,:3], e[:3]


def paths(people, clips):
    cam = {BASE+f"cameras/{s}/{s}-{v}.json":(i,j)
           for i,s in enumerate(people) for j,v in enumerate(VIEWS)}
    joints = {BASE+f"joints_3d/{s}/{s}-{c}.c3d":i for i,(s,c) in enumerate(clips)}
    return cam, joints


def read_c3d(path):
    import ezc3d
    c = ezc3d.c3d(str(path))
    p = {k:v["value"] for k,v in c["parameters"]["POINT"].items() if k != "__METADATA__"}
    require(p["UNITS"] == ["mm"] and p["SKEL"] == ["aspset_17j"] and p["RATE"][0] == 50,
            "units, frame rate or skeleton")
    labels = p["LABELS"]
    require(len(labels) == len(set(labels)) == 17, "identity labels")
    ids = [labels.index(k) for k in JOINTS]
    x = c["data"]["points"][:3].transpose(2,1,0)
    residual = c["data"]["meta_points"]["residuals"][0].T
    require(x.shape == (p["FRAMES"][0],17,3) and residual.shape == x.shape[:2], "frames")
    ok = np.isfinite(x).all(2) & np.isfinite(residual) & (residual >= 0)
    return x[:,ids], ok[:,ids], labels

def run(root, out):
    import ezc3d
    require(digest(PROTOCOL) == PLAN and ezc3d.__version__ == "1.5.19", "protocol or reader")
    people, clips = split(root)
    cams, poses = paths(people, clips)
    K, E = np.empty((13,3,3,3)), np.empty((13,3,3,4))
    for name, buf in read_members(root, "trainval-cameras", cams):
        pos = cams[name]
        K[pos], E[pos] = camera(buf)
    data = {}
    manifest, hashes = {}, set()
    with TemporaryDirectory() as td:
        temp = Path(td)/"training.c3d"
        for name, buf in read_members(root, "trainval-joints_3d", poses):
            j = poses[name]
            temp.write_bytes(buf)
            x, ok, labels = read_c3d(temp)
            require(x.shape[0] > 0, "empty")
            data[j] = x, ok
            fp = sha256(buf).hexdigest()
            hashes.add(fp)
            manifest[name] = dict(index=j, sha256=fp, frames=len(x), labels=labels)
    require(len(hashes) == len(clips), "duplicate motion")
    lengths = np.array([len(data[j][0]) for j in range(len(clips))])
    idx = np.repeat(np.arange(len(clips)), lengths)
    subject = np.repeat([people.index(s) for s,c in clips], lengths)
    frames = np.concatenate([np.arange(n) for n in lengths])
    x, ok = [np.concatenate([data[j][axis] for j in range(len(clips))]) for axis in (0,1)]
    require(len(x) == len(idx) == len(ok), "rows")
    out.mkdir()
    np.savez(out/"train.npz", K=K, E=E, x=x, ok=ok, subject=subject, clip=idx, frame=frames)
    dump(out/"members.json", manifest)
    stats = dict(sources=PINS, subjects=len(people), clips=len(clips), cameras=len(cams),
                 frames=len(x), unique_c3d=len(hashes), invalid_joint_counts=(~ok).sum(0).tolist(),
                 joints=JOINTS, min_frames=int(lengths.min()), max_frames=int(lengths.max()),
                 hz=50, units="mm", train_subjects_disjoint=True)
    dump(out/"inventory.json", stats)
    dump(out/"seal.json", dict(plan=PLAN, reader=digest(Path(__file__)),
         files={f.name:digest(f) for f in out.iterdir()}))
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
