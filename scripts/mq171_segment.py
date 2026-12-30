"""MQ171 same-view leg depth order. Only the sealed MQ81 training geometry is used.

python -B scripts/mq171_segment.py DATA NEW_DIR
Creates aggregate results and private per-view measurements and group counts.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq81_data import JOINTS, VIEWS, digest, dump, require
from mq81_views import load_data, SEAL

PLAN = Path(__file__).resolve().parents[1]/"reports/mq171_segment/protocol.md"
PIN = "10f8e7a91c0ce611136c59c599897abf9beda64863baf0f63a992d8569677bfc"
EPS = 1e-7
GAP = 100.


def verify(data, folder):
    info = json.loads((folder/"inventory.json").read_text())
    require(info["joints"] == list(JOINTS) and info["units"] == "mm" and info["hz"] == 50
            and info["train_subjects_disjoint"], "unexpected joint order, unit or split")
    i = data["subject"]
    c = data["clip"]
    require(len(i) == 81097 and data["x"].shape == (81097,4,3), "population")
    require(data["K"].shape == (13,3,3,3) and data["E"].shape == (13,3,3,4), "cameras")
    np.testing.assert_array_equal(data["K"][:,:,2], np.tile([0,0,1], (13,3,1)))
    unique, start, n = np.unique(c, return_index=True, return_counts=True)
    np.testing.assert_array_equal(unique, np.arange(390))
    np.testing.assert_array_equal(np.bincount(i[start]), np.full(13, 30))
    np.testing.assert_array_equal(np.repeat(i[start], n), i)
    np.testing.assert_array_equal(c, np.repeat(unique, n))
    np.testing.assert_array_equal(data["frame"], np.arange(len(c))-start[c])


def spaced(uv):
    delta = uv[...,0,:]-uv[...,1,:]
    return (delta[...,0] != 0) & (np.linalg.norm(delta, axis=-1) >= .035*2160)


def measure(xyz, K, ok):
    """Camera-space rows use the MQ81 joint order. Preserve invalid views as masks."""
    valid = ok & np.isfinite(xyz).all((-2,-1)) & (xyz[...,2] > 0).all(-1)
    clean = np.where(valid[...,None,None], xyz, [0.,0.,1.])
    uvw = clean @ K.swapaxes(-2,-1)
    uv = uvw[...,:2]/uvw[...,2:]
    inside = valid & ((uv >= 0) & (uv < [3840,2160])).all((-2,-1))
    ankle, knee = uv[...,:2,:], uv[...,2:,:]
    mid = (ankle+knee)*.5
    usable = inside & (np.linalg.norm(ankle-knee, axis=-1) > 1e-9).all(-1)
    compatible = usable & spaced(knee) & spaced(mid)
    a, k = clean[...,:2,2], clean[...,2:,2]
    h = 2*a*k/(a+k)
    m = (a+k)/2
    t = k/(a+k)
    segment = clean[...,2:,:]+t[...,None]*(clean[...,:2,:]-clean[...,2:,:])
    proj = segment @ K.swapaxes(-2,-1)
    reproj = np.abs(proj[...,:2]/proj[...,2:]-mid).max(initial=0.)
    np.testing.assert_allclose(h, segment[...,2], rtol=0, atol=1e-7)
    np.testing.assert_allclose(m-h, (k-a)**2/(2*(k+a)), rtol=0, atol=1e-7)
    require(reproj < 1e-6, "projected midpoint")
    depth = np.stack((a,k,h,m), axis=-1)
    dz = depth[...,0,:]-depth[...,1,:]
    return dict(dz=dz, valid=valid, inside=inside, usable=usable, compatible=compatible,
                endpoint_uv=uv), float(reproj)


def classify(x):
    a,k,h,m = np.moveaxis(x["dz"], -1, 0)
    valid, inside, use, compat = (x[key] for key in ("valid","inside","usable","compatible"))

    def strong(v):
        return np.abs(v) >= GAP

    def tie(v):
        return np.abs(v) <= EPS

    def rev(u,v):
        return (np.sign(u)*np.sign(v) < 0) & ~tie(u) & ~tie(v)

    flip = rev(k,a)
    far = inside & strong(k) & strong(a)
    usable_far = far & use
    cross = usable_far & flip
    matched = far & compat
    opposite = rev(k,h)
    require(not np.any(use & ~flip & ~tie(k) & ~tie(a) &
                       (opposite | rev(a,h) | rev(k,m) | rev(a,m))), "violated order")
    require(not np.any(cross & ~tie(h) & (opposite == rev(a,h))), "crossing partition")
    return dict(total=np.ones_like(inside), valid=valid, inside=inside,
                endpoint_tie=inside & (tie(a) | tie(k)), flip=inside & flip,
                near=inside & ~far, near_flip=inside & ~far & flip,
                far=far, far_flip=far & flip, usable=use, usable_far=usable_far,
                usable_far_flip=cross, knee_h=use & opposite, ankle_h=use & rev(a,h),
                knee_m=use & rev(k,m), h_m=use & rev(h,m),
                h_tie=use & tie(h), h_near=use & ~strong(h),
                kh_far=use & strong(k) & strong(h),
                kh_far_flip=use & strong(k) & strong(h) & opposite,
                far_knee_h=usable_far & opposite, far_ankle_h=usable_far & rev(a,h),
                far_knee_m=usable_far & rev(k,m), far_h_m=usable_far & rev(h,m),
                far_h_near=usable_far & ~strong(h), far_h_tie=usable_far & tie(h),
                cross_h_near=cross & ~strong(h), cross_h_tie=cross & tie(h),
                far_strong=usable_far & strong(h),
                far_knee_h_strong=usable_far & strong(h) & opposite,
                matched=matched, matched_flip=matched & flip,
                matched_knee_h=matched & opposite, matched_strong=matched & strong(h),
                matched_knee_h_strong=matched & opposite & strong(h))


RATES = dict(far_flip="far", far_knee_h="usable_far", far_knee_h_strong="far_strong",
             matched_flip="matched", matched_knee_h_strong="matched_strong",
             kh_far_flip="kh_far")


def rates(people, clips, name, base):
    wins, n = people[name], people[base]
    others = n.sum()-n
    keep = others > 0
    loo = (wins.sum()-wins[keep])/others[keep]
    pos = n > 0
    return dict(subjects=int(sum(wins > 0)), clips=int(sum(clips[name] > 0)),
                eligible_subjects=int(sum(pos)), eligible_clips=int(sum(clips[base] > 0)),
                mean=float((wins[pos]/n[pos]).mean()) if pos.any() else None,
                leave_one=[float(loo.min()),float(loo.max())] if loo.size else None)


def summarize(d, flags, stride):
    take = d["frame"] % stride == 0
    masks = {k:m[take] for k,m in flags.items()}

    def counts(group, n):
        return {k:np.bincount(d[group][take], weights=m.sum(1), minlength=n).astype(int)
                for k,m in masks.items()}

    people = counts("subject", 13)
    clips = counts("clip", 390)
    out = dict(counts={k:int(m.sum()) for k,m in masks.items()},
               camera={v:{k:int(m[:,i].sum()) for k,m in masks.items()}
                       for i,v in enumerate(VIEWS)},
               rates={k:rates(people, clips, k, b) for k,b in RATES.items()},
               people={k:people[k].tolist() for k in sorted(set(RATES)|set(RATES.values()))})
    for k, n in out["counts"].items():
        require(people[k].sum() == clips[k].sum() == n, "group sums")
    return out, {k:v.tolist() for k,v in clips.items()}


def run(folder, out):
    require(digest(PLAN) == PIN, "plan")
    data = load_data(folder)
    verify(data, folder)
    i = data["subject"]
    e = data["E"][i]
    xyz = np.einsum("nvij,nkj->nvki", e[...,:3], data["x"])+e[...,3][:,:,None,:]
    x, reproj = measure(xyz, data["K"][i], data["ok"].all(1)[:,None])
    uv = x["endpoint_uv"][...,:2,:]
    separated = np.linalg.norm(uv[:,:,0]-uv[:,:,1], axis=-1) >= 12
    in_view = ((uv >= 0) & (uv < [3840,2160])).all((-2,-1))
    np.testing.assert_array_equal([in_view.sum(), (in_view & separated).sum(),
        (in_view & separated & (abs(x["dz"][...,0]) >= GAP)).sum()], [243291,235001,180516])
    flags = classify(x)
    results = dict(seal=SEAL, protocol=PIN, views=list(VIEWS), denominators=RATES)
    private = {}
    for key, step in (("all",1),("seconds",50)):
        results[key], private[key] = summarize(data, flags, step)
        print(key, results[key]["counts"])
    out.mkdir()
    np.savez(out/"trace.npz", **x)
    dump(out/"clips.json", private)
    dump(out/"results.json", results)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), source=SEAL, protocol=PIN,
         reprojection_px=reproj, files={k:digest(out/k) for k in ("trace.npz","clips.json","results.json")}))
    print("reprojection",reproj,"seal",digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
