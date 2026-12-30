"""Check MQ171 with homogeneous projection and a ray/segment intersection.

python -B scripts/mq171_check.py DATA MEASURE PIN NEW_JSON --device cuda
Reads only sealed MQ81 geometry and the MQ171 trace, returns aggregate checks.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from mq81_data import digest, dump, require
from mq81_views import load_data, SEAL
from mq171_segment import PLAN, PIN


def geometry(data, device):
    import torch
    require(device == "cpu" or (device == "cuda" and torch.cuda.device_count() == 1),
            "expose one GPU for verification")
    t = lambda k: torch.as_tensor(data[k], device=device)
    x = t("x")
    xyz1 = torch.cat((x, torch.ones_like(x[...,:1])), dim=-1)
    matrix = (t("K") @ t("E"))[t("subject")]
    hom = xyz1[:,None] @ matrix.transpose(-1,-2)
    z = hom[...,2]
    valid = ((z > 0).all(-1) & torch.isfinite(hom).all(-1).all(-1) & t("ok").all(1)[:,None])
    hom = torch.where(valid[...,None,None], hom, hom.new_tensor([0.,0.,1.]))
    z = hom[...,2]
    uv = hom[...,:2]/z[...,None]
    inside = valid & ((uv.amin(-2) >= 0) & (uv.amax(-2) < uv.new_tensor([3840,2160]))).all(-1)
    foot, knee = uv[...,:2,:], uv[...,2:,:]
    midpoint = (foot+knee)/2
    gap = foot-knee
    defined = torch.linalg.vector_norm(gap, dim=-1) > 1e-9
    usable = inside & defined.all(-1)

    def apart(points):
        dx,dy = (points[...,1,:]-points[...,0,:]).unbind(-1)
        return (dx != 0) & (dx*dx+dy*dy >= (.035*2160)**2)

    match = usable & apart(knee) & apart(midpoint)
    # Select the better-conditioned projection equation for each bone.
    axis = gap.abs().argmax(-1,keepdim=True)
    line = hom[...,:2,:]-hom[...,2:,:]
    num = (midpoint*z[...,2:,None]-hom[...,2:,:2]).gather(-1,axis).squeeze(-1)
    den = (line[...,:2]-midpoint*line[...,2:]).gather(-1,axis).squeeze(-1)
    alpha = torch.where(defined, num/den, .5)
    require(bool(((alpha >= 0) & (alpha <= 1)).all()), "outside segment")
    hit = hom[...,2:,:]+alpha[...,None]*line
    residual = float((hit[...,:2]/hit[...,2:]-midpoint).abs().max())
    require(residual < 1e-6, "ray consistency")
    mid3 = ((xyz1[:,:2]+xyz1[:,2:])/2)[:,None] @ matrix.transpose(-1,-2)
    depths = torch.stack((z[...,:2], z[...,2:], hit[...,2], mid3[...,2]), dim=-1)
    delta = depths[...,0,:]-depths[...,1,:]
    out = dict(valid=valid, inside=inside, usable=usable, compatible=match, dz=delta, endpoint_uv=uv)
    return {k:v.cpu().numpy() for k,v in out.items()}, residual


def events(b):
    a,k,h,m = b["dz"].transpose(2,0,1)
    v,i,u,c = [b[k] for k in ("valid","inside","usable","compatible")]

    def order(q):
        return (q > 1e-7).astype(int)-(q < -1e-7).astype(int)

    def opposite(r,s):
        return order(r)*order(s) == -1

    def clear(q):
        return (q >= 100) | (q <= -100)

    e = opposite(a,k)
    z = opposite(k,h)
    far = i & clear(k) & clear(a)
    mid = u & far
    match = c & far
    pair = u & clear(k) & clear(h)
    return dict(total=np.full(i.shape, True), valid=v, inside=i, endpoint_tie=i & (order(a)*order(k)==0),
                flip=i & e, near=i ^ far, near_flip=(i ^ far) & e,
                far=far, far_flip=far & e, usable=u, usable_far=mid, usable_far_flip=mid & e,
                knee_h=u & z, ankle_h=u & opposite(a,h), knee_m=u & opposite(k,m), h_m=u & opposite(h,m),
                h_tie=u & (order(h)==0), h_near=u & ~clear(h), kh_far=pair, kh_far_flip=pair & z,
                far_knee_h=mid & z, far_ankle_h=mid & opposite(a,h), far_knee_m=mid & opposite(k,m),
                far_h_m=mid & opposite(h,m), far_h_near=mid & ~clear(h), far_h_tie=mid & (order(h)==0),
                cross_h_near=mid & e & ~clear(h), cross_h_tie=mid & e & (order(h)==0),
                far_strong=mid & clear(h), far_knee_h_strong=mid & clear(h) & z,
                matched=match, matched_flip=match & e, matched_knee_h=match & z,
                matched_strong=match & clear(h), matched_knee_h_strong=match & clear(h) & z)


def check(data, rebuilt, results, clips):
    """Sum in temporal clip order, then reduce clips to subjects."""
    masks = events(rebuilt)
    _, idx = np.unique(data["clip"], return_index=True)
    who = data["subject"][idx]
    for name in ("all","seconds"):
        res = results[name]
        require(set(res["counts"]) == set(masks), "statistics set")
        stride = np.ones_like(data["frame"], bool)
        if name == "seconds":
            stride[:] = False
            for block in np.split(np.arange(len(stride)),idx[1:]):
                stride[block[::50]] = True
        counts = {}
        for k, mask in masks.items():
            by_view = np.add.reduceat((mask & stride[:,None]).astype(int),idx,axis=0)
            totals = by_view.sum(1)
            np.testing.assert_array_equal(totals, clips[name][k])
            np.testing.assert_array_equal(by_view.sum(0),
                [res["camera"][v][k] for v in ("left","mid","right")])
            require(int(totals.sum()) == res["counts"][k], "count "+k)
            counts[k] = np.array([totals[who==s].sum() for s in range(13)])
            if k in res["people"]:
                np.testing.assert_array_equal(counts[k], res["people"][k])
        for k,b in results["denominators"].items():
            nq,nt = counts[k],counts[b]
            row = res["rates"][k]
            for key,metric in ((k,""),(b,"eligible_")):
                require(row[metric+"subjects"] == np.count_nonzero(counts[key]) and
                        row[metric+"clips"] == np.count_nonzero(clips[name][key]), "group support")
            avg = [p/q for p,q in zip(nq,nt) if q]
            loo = [(sum(nq)-p)/(sum(nt)-q) for p,q in zip(nq,nt) if q < sum(nt)]
            if avg:
                np.testing.assert_allclose(np.mean(avg),row["mean"])
            if loo:
                np.testing.assert_allclose([min(loo),max(loo)],row["leave_one"])
    return len(masks)


def run(folder, measure, pin, out, device):
    require(digest(measure/"seal.json")==pin and digest(PLAN)==PIN, "version")
    seal = json.loads((measure/"seal.json").read_text())
    require(seal["protocol"]==PIN and seal["source"]==SEAL and
            seal["code"]==digest(Path(__file__).with_name("mq171_segment.py")), "input pins")
    for key, h in seal["files"].items():
        require(digest(measure/key)==h, "trace mismatch")
    d = load_data(folder)
    b, error = geometry(d, device)
    with np.load(measure/"trace.npz", allow_pickle=False) as trace:
        for key in ("valid","inside","usable","compatible"):
            np.testing.assert_array_equal(b[key],trace[key])
        pix = float(np.max(abs(b["endpoint_uv"]-trace["endpoint_uv"])))
        gap = abs(b["dz"]-trace["dz"])
        gap[...,2][~b["usable"]] = 0.
        delta = float(gap.max())
        require(pix < 1e-6 and delta < 1e-5, "coordinate precision")
        old = events(trace)
        for k,v in events(b).items():
            np.testing.assert_array_equal(v, old[k])
    result = json.loads((measure/"results.json").read_text())
    clips = json.loads((measure/"clips.json").read_text())
    count = check(d,b,result,clips)
    stats = dict(views=int(b["valid"].size), device=device, fields=count,
                 pixel_error=pix, ray_error_px=error, dz_error_mm=delta,
                 matched_counts=True, input_digest=digest(measure/"results.json"))
    dump(out,stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("measure",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    run(**vars(p.parse_args()))
