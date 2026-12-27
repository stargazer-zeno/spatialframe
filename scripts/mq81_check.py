"""Recount MQ81 using native C3D float records and homogeneous projection.

python -B scripts/mq81_check.py RAW DATA VIEWS NEW_JSON
This parser accepts only the original pinned training packages and observed layout.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from mq81_data import require, digest, dump, split, paths, read_members, JOINTS
from mq81_views import load_data, SEAL


def native(blob, labels):
    """Independent C3D data section read for little-endian float points without analog."""
    block, magic, joints, analog, first, last, _, scale, start, samples, fps = struct.unpack_from(
        "<BB5HfHHf", blob)
    require(magic == 80 and blob[(block-1)*512+3] == 84, "not little endian C3D")
    require(joints == len(labels) == 17 and scale < 0 and fps == 50 and analog == samples == 0,
            "not an ASPset motion")
    n = 1 + last - first
    values = np.frombuffer(blob, dtype="<f4", count=n*17*4, offset=(start-1)*512)
    return values.reshape(n,17,4)[:, [labels.index(j) for j in JOINTS], :3]


def raw_check(root, data, d):
    people, clips = split(root)
    cams, joints = paths(people,clips)
    files = json.loads((data/"members.json").read_bytes())
    for name,blob in read_members(root, "trainval-joints_3d", joints):
        i = joints[name]
        indices = d["clip"] == i
        native_points = native(blob, files[name]["labels"])
        np.testing.assert_array_equal(native_points, d["x"][indices])
        np.testing.assert_array_equal(np.arange(len(native_points)), d["frame"][indices])
        require((d["subject"][indices] == people.index(clips[i][0])).all(), "subject mismatch")
    for name,blob in read_members(root, "trainval-cameras", cams):
        c = json.loads(blob)
        idx = cams[name]
        np.testing.assert_array_equal(np.reshape(c["intrinsic_matrix"], (3,4))[:,:3], d["K"][idx])
        np.testing.assert_array_equal(np.reshape(c["extrinsic_matrix"], (4,4))[:3], d["E"][idx])
    require(d["ok"].all(), "review missing data before raw verification")


def independently_project(d):
    """Derive alternate camera distances from the product of quadratic roots."""
    near, low, plane, space, ambiguity, image = [], [], [], [], [], []
    for idx in range(len(d["K"])):
        x = d["x"][d["subject"] == idx]
        h = np.concatenate([x,np.ones(x.shape[:-1]+(1,))],axis=2)
        E = d["E"][idx]
        down = E[:,1,:3].mean(0)
        rows = []
        for e, k in zip(E, d["K"][idx]):
            pix = h @ (k@e).T
            uv = pix[:,:2,:2] / pix[:,:2,2:]
            z = pix[:,:2,2]
            dz = z[:,0]-z[:,1]
            dx, dy = (uv[:,1]-uv[:,0]).T
            space_ok = np.hypot(dx,dy) >= 12
            require((z > 0).all() and (uv >= 0).all() and (uv < [3840,2160]).all(), "bounds")
            ray = np.concatenate([uv, np.ones(uv.shape[:2]+(1,))],axis=2) @ np.linalg.inv(k).T
            dot = ray @ (e[:,:3] @ down)
            p = np.where((dot.min(1) > 0) & (dot[:,0] != dot[:,1]), dot[:,1] > dot[:,0], dy > 0)
            xyz = h @ e.T
            k2 = np.square(xyz[:,2:]).sum(-1)
            bone2 = np.square(xyz[:,:2]-xyz[:,2:]).sum(-1)
            z2 = (k2-bone2)/(z*np.square(ray).sum(-1))
            choices = np.stack([z,np.where(z2>0,z2,z)],axis=0)
            amin, amax = choices.min(0), choices.max(0)
            alt = np.where(dz>0,amax[:,1]-amin[:,0],amax[:,0]-amin[:,1]) >= 100
            rows.append((dz,dy,p,space_ok,alt,uv))
        for array, vals in zip((near,low,plane,space,ambiguity,image),zip(*rows)):
            array.append(np.stack(vals,axis=1))
    return [np.concatenate(items) for items in (near,low,plane,space,ambiguity,image)]


def audit(d, trace, output):
    z,y,plane,ok,alt,uv = independently_project(d)
    error = np.max(abs(uv-trace["uv"]))
    require(error < 1e-7, "projection")
    np.testing.assert_allclose(z,trace["dz"],atol=1e-7)
    np.testing.assert_allclose(y,trace["dy"],atol=1e-7)
    np.testing.assert_array_equal(plane,trace["plane"])
    main = ok & (abs(z)>=100) & (abs(y)>=5)
    np.testing.assert_array_equal(main & alt, trace["ambiguous"])
    masks = dict(main=main, seconds=main & (d["frame"][:,None]%50==0),
                 strict=ok & (abs(z)>=150) & (abs(y)>=10))
    pairs = [(0,1),(1,2),(0,2)]
    out = {}
    for name,passed in masks.items():
        c = output[name]
        rows = np.zeros_like(trace[name])
        support = set()
        for j,(u,v) in enumerate(pairs):
            active = passed[:,u] & passed[:,v]
            flip = z[:,u]*z[:,v] < 0
            vertical = y[:,u]*y[:,v] < 0
            values = np.array([4,2,1,3])[2*flip.astype(int) + vertical]
            rows[:,j] = np.where(active,values,0)
            for clip in np.unique(d["clip"][rows[:,j]==2]):
                code = rows[d["clip"]==clip,j]
                a = np.flatnonzero(code==1)//50
                b = np.flatnonzero(code==2)//50
                if (a[:,None]!=b).any():
                    support.add((int(clip),j))
        np.testing.assert_array_equal(rows,trace[name])
        ids = {clip for clip,j in support}
        require(len(support) == c["matched"]["clip_camera"] and len(ids) == c["matched"]["clips"]
                and len(set(d["subject"][np.isin(d["clip"],list(ids))])) == c["matched"]["people"],
                "same clip")
        for i,label in enumerate("ABCD",1):
            stats = c["combined"]["strata"][label]
            ii, jj = np.where(rows == i)
            require(len(ii) == stats["pairs"] and len(set(d["clip"][ii])) == stats["clips"]
                    and len(set(d["subject"][ii])) == stats["people"], "group counts")
            for tool,pred in (("low",y>0),("plane",plane)):
                matches = (z>0) == pred
                correct = np.stack([matches[:,u].astype(int)+matches[:,v] for u,v in pairs],axis=1)
                answers = correct[rows==i]
                require(sum(answers==2)==stats[tool]["both"] and sum(answers==0)==stats[tool]["both_wrong"]
                        and sum(answers!=1)==stats[tool]["transition"], "control")
        out[name] = int((rows!=0).sum())
    return dict(frames=len(z), frame_views=z.size, checked_conditions=3*len(z)*3,
                matches=out, ambiguous=int(trace["ambiguous"].sum()),
                max_projection_error_px=float(error))


def run(root,data,views,out):
    d = load_data(data)
    raw_check(root,data,d)
    seal = json.loads((views/"seal.json").read_bytes())
    require(seal["source"] == SEAL, "source")
    for name,fp in seal["files"].items():
        require(digest(views/name) == fp, "changed outcome")
    stats = json.loads((views/"results.json").read_bytes())
    with np.load(views/"trace.npz", allow_pickle=False) as f:
        record = audit(d,dict(f),stats)
    record["views"] = digest(views/"seal.json")
    dump(out,record)
    print(record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","data","views","out"):
        cli.add_argument(arg,type=Path)
    run(**vars(cli.parse_args()))
