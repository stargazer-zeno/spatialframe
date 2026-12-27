"""Audit same-frame order changes, position controls and single-view ambiguity.

python -B scripts/mq81_views.py DATA NEW
Reads only the pinned geometry from mq81_data. Emits private projections and public counts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import mq81_data as src
from mq81_data import require, digest, dump

SEAL = "e579f8152fc1d9287c5c6aecd168a64f11e0c5c5c9b0b3e3b5d336ec0807a4bd"
FIRST = np.array([0,1,0])
SECOND = np.array([1,2,2])
PAIRS = ("left_mid", "mid_right", "left_right")
CASES = ("A", "B", "C", "D")


def alternate(ankles, knees):
    """Second intersection of each camera ray with its knee-centred sphere."""
    ray = ankles/ankles[...,2:]
    return 2*(ray*knees).sum(-1)/(ray*ray).sum(-1) - ankles[...,2]


def ambiguity(ankles, knees, m):
    a, k = ankles[m], knees[m]
    z = a[...,2]
    alt = alternate(a, k)
    hit = np.zeros(len(a), bool)
    for which in ((1,0), (0,1), (1,1)):
        t = np.where(which, alt, z)
        hit |= (t.min(1) > 0) & ((t[:,0]-t[:,1])*np.sign(z[:,0]-z[:,1]) <= -100)
    max_bone, max_reproj = 0., 0.
    valid = alt > 0
    if valid.any():
        old, center = a[valid], k[valid]
        new = old * (alt[valid]/old[:,2])[:,None]
        delta = np.linalg.norm(old-center, axis=-1) - np.linalg.norm(new-center, axis=-1)
        max_bone = float(np.max(abs(delta)))
        max_reproj = float(np.max(abs(old/old[:,2:]-new/new[:,2:])))
        require(max_bone < 1e-6 and max_reproj < 1e-10, "alternative geometry")
    result = np.zeros_like(m)
    result[m] = hit
    return result, dict(eligible=len(a), ambiguous=int(hit.sum()),
                        max_bone_error_mm=max_bone, max_ray_error=max_reproj)


def project(d):
    K, E, person = d["K"], d["E"], d["subject"]
    R = E[...,:3]
    r, t = R[person], E[person,...,3]
    xyz = np.einsum("nvij,nkj->nvki", r, d["x"]) + t[:,:,None,:]
    a, k = xyz[:,:,:2], xyz[:,:,2:]
    z = a[...,2]
    ok = (d["ok"][:,:2].all(1)[:,None] & (z.min(2) > 0))
    rays = a / np.where(z[...,None] > 0, z[...,None], 1)
    uv = (rays @ K[person].swapaxes(-1,-2))[...,:2]
    inside = ok & ((uv >= 0) & (uv < [3840,2160])).all((2,3))
    delta = uv[:,:,1]-uv[:,:,0]
    separate = inside & (np.linalg.norm(delta, axis=2) >= 12)
    dz, dy = z[:,:,0]-z[:,:,1], delta[:,:,1]
    # The columns of the rotations define world axes in each camera.
    down = R[:,:,1].sum(1)
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    normal = np.einsum("pvij,pj->pvi", R, down)[person]
    dot = (rays*normal[:,:,None,:]).sum(-1)
    usable = (dot.min(2) > 0) & (dot[:,:,0] != dot[:,:,1])
    plane = np.where(usable, dot[:,:,1] > dot[:,:,0], dy > 0)
    main = separate & (abs(dz) >= 100) & (abs(dy) >= 5)
    eligible = main & d["ok"][:,2:].all(1)[:,None] & (k[...,2].min(2) > 0)
    amb, details = ambiguity(a,k,eligible)
    angles = []
    for l,h in zip(FIRST,SECOND):
        v, w = R[:,l,2], R[:,h,2]
        cosine = (v*w).sum(1)/(np.linalg.norm(v,axis=1)*np.linalg.norm(w,axis=1))
        deg = np.rad2deg(np.arccos(np.clip(cosine,-1,1)))
        angles.append([float(deg.min()), float(deg.max())])
    trace = dict(dz=dz, dy=dy, ok=ok, inside=inside, separate=separate,
                 plane=plane, available=usable, ambiguous=amb, uv=uv)
    return trace, dict(ambiguity=details, angles_deg=dict(zip(PAIRS,angles)))


def codes(depth_right, lower_right):
    """A Z only, B y only, C both, D neither."""
    z = depth_right[:,FIRST] != depth_right[:,SECOND]
    y = lower_right[:,FIRST] != lower_right[:,SECOND]
    return np.where(z, np.where(y, 3, 1), np.where(y, 2, 4))


def paired(pred, truth, active):
    match = pred == truth
    a = match[:,FIRST][active]
    b = match[:,SECOND][active]
    return dict(both=int((a & b).sum()), both_wrong=int((~a & ~b).sum()),
                transition=int((a == b).sum()), single=int((a != b).sum()))


def support(m, d):
    i,j = np.nonzero(m)
    g = d["subject"][i]
    dist = np.bincount(g, minlength=len(d["K"]))
    return dict(pairs=len(g), frames=len(set(i)), people=len(set(g)),
                clips=len(set(d["clip"][i])), cameras=len(set(j)),
                peak=float(dist.max()/len(i)) if len(i) else None,
                by_person=dist.tolist())

def matched(ab, d):
    """Count clips supporting both A and B in distinct seconds at the same pair."""
    buckets = {}
    for i,j in zip(*np.where((ab == 1) | (ab == 2))):
        key = (d["subject"][i],d["clip"][i],j)
        buckets.setdefault(key, [set(),set()])[ab[i,j]-1].add(d["frame"][i]//50)
    found = [k for k,(a,b) in buckets.items() if a and b and len(a | b) > 1]
    return dict(people=len({k[0] for k in found}), clips=len({k[1] for k in found}),
                clip_camera=len(found), per_pair={name:sum(1 for k in found if k[2] == j)
                                                 for j,name in enumerate(PAIRS)})


def summarize(d, p, stride=1, mm=100, pixels=5):
    z, y = p["dz"] > 0, p["dy"] > 0
    steps = {"all":np.broadcast_to((d["frame"] % stride == 0)[:,None],z.shape)}
    for k,mask in [("valid",p["ok"]), ("in_frame",p["inside"]), ("spaced",p["separate"]),
                   ("depth",abs(p["dz"]) >= mm), ("height",abs(p["dy"]) >= pixels)]:
        steps[k] = steps[next(reversed(steps))] & mask
    keep = steps["height"]
    active = keep[:,FIRST] & keep[:,SECOND]
    ab = np.where(active, codes(z,y), 0)
    stages = {k:dict(views=int(m.sum()),pairs=int((m[:,FIRST]&m[:,SECOND]).sum()))
              for k,m in steps.items()}

    def summary(m):
        return dict(**support(m, d), low=paired(y,z,m), plane=paired(p["plane"],z,m))

    def group(m):
        n = int(m.sum())
        flip = int((m & ((ab == 1) | (ab == 3))).sum())
        return dict(all=summary(m), flip=flip, majority=max(flip,n-flip),
                    strata={key:summary(m & (ab == j)) for j,key in enumerate(CASES,1)})

    by_view = {name:group(active & (np.arange(3) == j)) for j,name in enumerate(PAIRS)}
    res = dict(stages=stages, combined=group(active), cameras=by_view, matched=matched(ab,d),
               plane_fallback=int((keep & ~p["available"]).sum()),
               camera_majority=sum(b["majority"] for b in by_view.values()),
               ambiguous_views=int((keep & p["ambiguous"]).sum()))
    return ab, res


def decision(full, seconds):
    tests = {}
    ab = full["combined"]["strata"]
    for k in ("A","B"):
        v = ab[k]
        tests[k] = (v["people"] >= 8 and v["clips"] >= 40 and v["cameras"] >= 2 and
                    v["peak"] <= .35)
        s = seconds["combined"]["strata"][k]
        tests[k+"_sparse"] = s["people"] >= 6 and s["clips"] >= 20
    both = full["matched"]
    tests["within_clip"] = both["people"] >= 6 and both["clips"] >= 20
    for key in ("low", "plane"):
        tests[key+"_insufficient"] = any(ab[k][key]["both"] < .90*ab[k]["pairs"]
                                        for k in ("A","B"))
    return dict(checks=tests, support=all(tests.values()))


def load_data(folder):
    require(digest(folder/"seal.json") == SEAL, "input seal")
    info = json.loads((folder/"seal.json").read_bytes())
    require(info["plan"] == digest(src.PROTOCOL) == src.PLAN and
            digest(Path(src.__file__)) == info["reader"], "source")
    for k,v in info["files"].items():
        require(digest(folder/k) == v, "input " + k)
    with np.load(folder/"train.npz", allow_pickle=False) as f:
        return dict(f)


def run(folder, out):
    d = load_data(folder)
    p, stats = project(d)
    for k,stride,mm,pixels in (("main",1,100,5), ("seconds",50,100,5), ("strict",1,150,10)):
        p[k], s = summarize(d,p,stride,mm,pixels)
        stats[k] = s
        print(k, s["stages"]["height"], s["matched"])
        for label,v in s["combined"]["strata"].items():
            print(label,v["pairs"],v["people"],v["clips"],round(v["peak"] or 0,3),
                  v["low"]["both"],v["plane"]["both"])
    stats["decision"] = decision(stats["main"], stats["seconds"])
    print(stats["ambiguity"],stats["decision"])
    out.mkdir()
    np.savez(out/"trace.npz", **p)
    dump(out/"results.json", stats)
    dump(out/"seal.json", dict(source=SEAL, code=digest(Path(__file__)),
         files={f.name:digest(f) for f in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
